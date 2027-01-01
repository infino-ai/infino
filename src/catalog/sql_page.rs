// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A page of one table's rows, a count, groups or totals of them, read without
//! planning the statement.
//!
//! `SELECT a, b FROM t WHERE p [ORDER BY c] LIMIT k` asks for the first `k`
//! live rows `p` keeps, by `c`, or in any order without one. Where few rows
//! are read, of a small table or of those an index finds, planning that
//! statement (the analyzer and optimizer passes over the table's schema, then
//! the physical plan) costs more than reading the rows. [`read_page`] walks
//! the table's files instead ([`rows_where`](crate::supertable::Supertable::rows_where)) and returns
//! the rows the statement would, typed as the statement types them. A
//! statement of any other shape, and any page the walk declines, is planned.
//! Rows of equal sort values come in any order, which may differ from page to
//! page.
//!
//! `SELECT k, SUM(a) FROM t WHERE p GROUP BY k [ORDER BY k] [LIMIT n]` reads its
//! few rows the same way and hands them to the aggregate and the sort a plan
//! would run.

#[cfg(test)]
use std::cell::Cell;
use std::{collections::HashSet, ops::ControlFlow, sync::Arc};

use arrow::{
    compute::{SortOptions, cast},
    record_batch::RecordBatch,
};
use arrow_array::Int64Array;
use arrow_schema::{DataType, Field, Schema, SchemaRef};
use datafusion::{
    common::{DFSchema, TableReference, float_semantics::has_float_leaf},
    datasource::memory::MemorySourceConfig,
    error::DataFusionError,
    execution::{TaskContext, context::ExecutionProps, session_state::SessionState},
    logical_expr::{
        Expr, ExprSchemable,
        expr::{AggregateFunction, AggregateFunctionParams},
        expr_rewriter::unnormalize_col,
        lit,
        physical_planning_context::PhysicalPlanningContext,
        simplify::SimplifyContext,
    },
    optimizer::simplify_expressions::ExprSimplifier,
    physical_expr::{
        LexOrdering, PhysicalExpr, PhysicalSortExpr, aggregate::LoweredAggregateBuilder,
        create_physical_expr, expressions::Column,
    },
    physical_plan::{
        ExecutionPlan,
        aggregates::{AggregateExec, AggregateMode, PhysicalGroupBy},
        projection::ProjectionExec,
        sorts::sort::SortExec,
    },
    sql::{
        parser::Statement as DFStatement,
        planner::IdentNormalizer,
        sqlparser::ast::{
            Expr as SqlExpr, ExprWithAlias, Function, FunctionArg, FunctionArgExpr,
            FunctionArguments, GroupByExpr, LimitClause, ObjectNamePart, OrderBy, OrderByExpr,
            OrderByKind, OrderByOptions, OrderBySort, Query, Select, SelectFlavor, SelectItem,
            SetExpr, Statement as SqlStatement, TableFactor, TableWithJoins, Value as SqlValue,
            ValueWithSpan, Visit, Visitor, WildcardAdditionalOptions,
        },
    },
};
use tracing::debug;

use crate::{
    InfinoError, QueryCancel,
    catalog::OpenedTable,
    error::datafusion_error,
    memory::past_process_limit,
    runtime_metrics::op_stats::{self, OpStatsCollector},
    supertable::{
        error::QueryError,
        handle::{Supertable as SupertableHandle, SupertableReader},
        query::{
            exec::common::{collect_plan_metered, run_within_process_limit},
            sorted::{SortKey, is_row_condition, is_row_value},
            sql::{NamedColumns, SqlSchemas},
        },
    },
    utils::trace::detail_span,
};

/// The name the planner gives a `COUNT(*)` the statement does not name.
const COUNT_NAME: &str = "count(*)";

/// Most expressions one inside another in a statement read without a plan. Its
/// condition is copied by recursion on the caller's stack, which in a debug build
/// takes about 4.4 KiB for each: 64 take 280 KiB, about a quarter of the 1 MiB a
/// caller's thread may have.
const MAX_NESTED_EXPRS: usize = 64;

/// Most rows grouped, or totalled, without a plan: past it the statement's own
/// time outweighs planning it.
const MAX_GROUPED_ROWS: usize = 4096;

/// The aggregates answered without a plan: those whose answer does not hang on
/// the order of the rows, but for the last digits of a float.
const GROUPED_CALLS: [&str; 5] = ["avg", "count", "max", "min", "sum"];

#[cfg(test)]
thread_local! {
    /// Whether this thread's statements skip the walk, so a test can read
    /// the planned statement's answer to compare the walk's against.
    static STATEMENT_ONLY: Cell<bool> = const { Cell::new(false) };
    /// The statements of this thread answered without a plan, so a test can
    /// tell which way one was.
    static PAGES_WALKED: Cell<u64> = const { Cell::new(0) };
}

/// A statement [`read_plain`] answers without a plan.
#[derive(Debug)]
pub(crate) enum PlainRead {
    Page(PlainPage),
    Count(PlainCount),
    Groups(PlainGroups),
}

impl PlainRead {
    /// `statement` as one, when it is a [`PlainPage`], a [`PlainCount`] or
    /// [`PlainGroups`].
    /// `normalize` is the session's identifier normalization, which the planner
    /// applies to the same names.
    pub(crate) fn of(statement: &DFStatement, normalize: bool) -> Option<Self> {
        let DFStatement::Statement(statement) = statement else {
            return None;
        };
        let SqlStatement::Query(query) = statement.as_ref() else {
            return None;
        };
        let select = plain_select(query)?;
        if query.visit(&mut NestedExprs::default()).is_break() {
            return None;
        }
        let normalizer = IdentNormalizer::new(normalize);
        match plain_count(&select, &normalizer) {
            Some(count) => Some(Self::Count(count)),
            None => plain_page(&select, &normalizer)
                .map(Self::Page)
                .or_else(|| plain_groups(&select, &normalizer).map(Self::Groups)),
        }
    }

    /// The table it reads, normalized as the planner names it.
    pub(crate) fn table(&self) -> &str {
        match self {
            Self::Page(page) => &page.table,
            Self::Count(count) => &count.table,
            Self::Groups(groups) => &groups.table,
        }
    }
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

/// What `SELECT COUNT(*) FROM table [WHERE predicate]` asks for, or a count of
/// the rows of `SELECT value FROM table [WHERE predicate] LIMIT most`.
#[derive(Debug)]
pub(crate) struct PlainCount {
    table: String,
    predicate: Option<SqlExpr>,
    /// The `LIMIT` of the rows counted.
    most: Option<u64>,
    /// The name of the output column.
    name: String,
}

/// What `SELECT keys and aggregates FROM table [WHERE predicate] [GROUP BY keys]
/// [ORDER BY outputs] [LIMIT most]` asks for, or `SELECT * FROM (groups) derived
/// [ORDER BY values] [LIMIT most]`.
#[derive(Debug)]
pub(crate) struct PlainGroups {
    table: String,
    /// What it selects, each with the name it gives it, if any.
    outputs: Vec<(SqlExpr, Option<String>)>,
    keys: Vec<GroupKey>,
    predicate: Option<SqlExpr>,
    /// The name of the derived table, when the order and the limit are of one.
    derived: Option<String>,
    /// Its `ORDER BY`, over the outputs, empty without one.
    order: Vec<(SqlExpr, SortOptions)>,
    most: Option<u64>,
}

/// One part of a `GROUP BY`.
#[derive(Debug)]
enum GroupKey {
    /// The output at this place.
    Output(usize),
    /// A column of the table or, where it has none of that name, an output.
    Named(String, SqlExpr),
    Value(SqlExpr),
}

/// The clauses of a `SELECT` over one relation that has no others.
struct PlainSelect<'a> {
    projection: &'a [SelectItem],
    relation: &'a TableFactor,
    predicate: Option<&'a SqlExpr>,
    group_by: &'a [SqlExpr],
    order_by: Option<&'a OrderBy>,
    limit: Option<&'a SqlExpr>,
}

/// What `SELECT columns FROM table [WHERE predicate] [ORDER BY columns] LIMIT
/// limit` asks for.
#[derive(Debug)]
pub(crate) struct PlainPage {
    /// The table the statement reads, normalized as the planner names it.
    table: String,
    /// The columns it selects, normalized, in order; `None` for `*`.
    columns: Option<Vec<OutputColumn>>,
    /// Its `WHERE`, if it has one.
    predicate: Option<SqlExpr>,
    /// Its `ORDER BY`, empty without one.
    order: Vec<SortKey>,
    /// Its `LIMIT`.
    limit: usize,
}

/// A column of the table and the name the statement gives it.
#[derive(Debug, Clone)]
struct OutputColumn {
    column: String,
    name: String,
}

/// `query` as a [`PlainSelect`]: `None` for an offset, `DISTINCT`, join, CTE,
/// set operation or any clause beyond a `WHERE`, a `GROUP BY` of expressions, an
/// `ORDER BY` and a `LIMIT`.
///
/// The structs are matched field by field, with no `..`, so a clause a
/// later parser adds fails to compile here instead of being ignored.
fn plain_select(query: &Query) -> Option<PlainSelect<'_>> {
    let Query {
        with: None,
        body,
        order_by,
        limit_clause,
        fetch: None,
        locks,
        for_clause: None,
        settings: None,
        format_clause: None,
        pipe_operators,
    } = query
    else {
        return None;
    };
    let limit = match limit_clause {
        None => None,
        Some(LimitClause::LimitOffset {
            limit: Some(limit),
            offset: None,
            limit_by,
        }) if limit_by.is_empty() => Some(limit),
        Some(_) => return None,
    };
    if !locks.is_empty() || !pipe_operators.is_empty() {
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
    Some(PlainSelect {
        projection,
        relation,
        predicate: selection.as_ref(),
        group_by,
        order_by: order_by.as_ref(),
        limit,
    })
}

/// The table `relation` names by a single plain name, normalized: `None` for
/// an alias, a table function or any clause beyond the name.
fn plain_table(relation: &TableFactor, normalizer: &IdentNormalizer) -> Option<String> {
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
    Some(normalizer.normalize(table.clone()))
}

/// `limit` when it is a literal row count: the planner refuses one past an
/// `i64`.
fn literal_limit(limit: &SqlExpr) -> Option<u64> {
    match limit {
        SqlExpr::Value(ValueWithSpan {
            value: SqlValue::Number(limit, false),
            ..
        }) => u64::try_from(limit.parse::<i64>().ok()?).ok(),
        _ => None,
    }
}

/// `select` as a [`PlainCount`], when it selects `COUNT(*)` alone, named or
/// not, from a table or from the rows of a plain `SELECT` of one literal under
/// a `LIMIT`.
fn plain_count(select: &PlainSelect<'_>, normalizer: &IdentNormalizer) -> Option<PlainCount> {
    let PlainSelect {
        projection: [item],
        relation,
        predicate,
        group_by: [],
        order_by: None,
        limit: None,
    } = select
    else {
        return None;
    };
    let (counted, name) = match item {
        SelectItem::UnnamedExpr(expr) => (expr, COUNT_NAME.to_owned()),
        SelectItem::ExprWithAlias { expr, alias } => (expr, normalizer.normalize(alias.clone())),
        _ => return None,
    };
    if !counts_every_row(counted) {
        return None;
    }
    let TableFactor::Derived {
        lateral: false,
        subquery,
        alias,
        sample: None,
    } = relation
    else {
        return Some(PlainCount {
            table: plain_table(relation, normalizer)?,
            predicate: predicate.cloned(),
            most: None,
            name,
        });
    };
    let PlainSelect {
        projection:
            [
                SelectItem::UnnamedExpr(SqlExpr::Value(value))
                | SelectItem::ExprWithAlias {
                    expr: SqlExpr::Value(value),
                    ..
                },
            ],
        relation,
        predicate: inner,
        group_by: [],
        order_by: None,
        limit: Some(limit),
    } = plain_select(subquery)?
    else {
        return None;
    };
    let plans = match &value.value {
        SqlValue::Number(number, false) => number.parse::<i64>().is_ok(),
        SqlValue::SingleQuotedString(_) | SqlValue::Boolean(_) | SqlValue::Null => true,
        _ => false,
    };
    if !plans {
        return None;
    }
    let renames = alias
        .as_ref()
        .is_some_and(|a| !a.columns.is_empty() || a.at.is_some());
    if predicate.is_some() || renames {
        return None;
    }
    Some(PlainCount {
        table: plain_table(relation, normalizer)?,
        predicate: inner.cloned(),
        most: Some(literal_limit(limit)?),
        name,
    })
}

/// Whether `expr` is `COUNT(*)`, with no filter, window or other clause.
fn counts_every_row(expr: &SqlExpr) -> bool {
    let SqlExpr::Function(Function {
        name,
        uses_odbc_syntax: false,
        parameters: FunctionArguments::None,
        args: FunctionArguments::List(args),
        filter: None,
        null_treatment: None,
        over: None,
        within_group,
    }) = expr
    else {
        return false;
    };
    let named_count = matches!(
        name.0.as_slice(),
        [ObjectNamePart::Identifier(name)]
            if name.quote_style.is_none() && name.value.eq_ignore_ascii_case("count")
    );
    named_count
        && within_group.is_empty()
        && args.duplicate_treatment.is_none()
        && args.clauses.is_empty()
        && args.args == [FunctionArg::Unnamed(FunctionArgExpr::Wildcard)]
}

/// `select` as a [`PlainPage`], when it is one: plain column names, renamed or
/// not, or a bare `*`, from one table named by a single plain name, with a literal `LIMIT`
/// and, if any, an `ORDER BY` of plain column names.
fn plain_page(select: &PlainSelect<'_>, normalizer: &IdentNormalizer) -> Option<PlainPage> {
    if !select.group_by.is_empty() {
        return None;
    }
    let table = plain_table(select.relation, normalizer)?;
    let limit = usize::try_from(literal_limit(select.limit?)?).ok()?;
    let columns = match select.projection {
        [SelectItem::Wildcard(options)] if *options == plain_wildcard(options) => None,
        items => {
            let columns: Vec<OutputColumn> = items
                .iter()
                .map(|item| match item {
                    SelectItem::UnnamedExpr(SqlExpr::Identifier(column)) => {
                        let column = normalizer.normalize(column.clone());
                        let name = column.clone();
                        Some(OutputColumn { column, name })
                    }
                    SelectItem::ExprWithAlias {
                        expr: SqlExpr::Identifier(column),
                        alias,
                    } => Some(OutputColumn {
                        column: normalizer.normalize(column.clone()),
                        name: normalizer.normalize(alias.clone()),
                    }),
                    _ => None,
                })
                .collect::<Option<_>>()?;
            // The planner refuses a name given twice; it reports that.
            let distinct: HashSet<&String> = columns.iter().map(|c| &c.name).collect();
            if columns.is_empty() || distinct.len() != columns.len() {
                return None;
            }
            Some(columns)
        }
    };
    let mut order = match select.order_by {
        Some(order_by) => sort_keys(order_by, normalizer)?,
        None => Vec::new(),
    };
    // A name the statement gives a column comes before the table's own.
    for key in &mut order {
        let output = columns.iter().flatten().find(|c| c.name == key.column);
        if let Some(output) = output {
            key.column.clone_from(&output.column);
        }
    }
    Some(PlainPage {
        table,
        columns,
        predicate: select.predicate.cloned(),
        order,
        limit,
    })
}

/// `select` as [`PlainGroups`], when it selects groups or totals from one table
/// named by a single plain name, or all of what such a statement with no order and
/// no limit selects.
fn plain_groups(select: &PlainSelect<'_>, normalizer: &IdentNormalizer) -> Option<PlainGroups> {
    let inner;
    let (grouped, derived) = match select.relation {
        TableFactor::Derived {
            lateral: false,
            subquery,
            alias: Some(alias),
            sample: None,
        } => {
            inner = plain_select(subquery)?;
            let selects_all = matches!(
                select.projection,
                [SelectItem::Wildcard(options)] if *options == plain_wildcard(options)
            );
            let is_plain = selects_all
                && select.predicate.is_none()
                && select.group_by.is_empty()
                && alias.columns.is_empty()
                && alias.at.is_none()
                && inner.order_by.is_none()
                && inner.limit.is_none();
            if !is_plain {
                return None;
            }
            (&inner, Some(normalizer.normalize(alias.name.clone())))
        }
        _ => (select, None),
    };
    let order = match select.order_by {
        Some(order_by) => sort_values(order_by)?,
        None => Vec::new(),
    };
    // Only over a derived table do the names in a value mean outputs alone.
    let is_output =
        |(by, _): &(&SqlExpr, _)| matches!(by, SqlExpr::Identifier(_) | SqlExpr::Value(_));
    if derived.is_none() && !order.iter().all(is_output) {
        return None;
    }
    let limit = select.limit.map(literal_limit);
    Some(PlainGroups {
        derived,
        order: order
            .into_iter()
            .map(|(by, options)| (by.clone(), options))
            .collect(),
        most: match limit {
            Some(limit) => Some(limit?),
            None => None,
        },
        ..groups_of(grouped, normalizer)?
    })
}

/// The groups or totals of `select`, whatever its order and limit: it has a
/// `GROUP BY` or selects nothing but calls that may aggregate.
fn groups_of(select: &PlainSelect<'_>, normalizer: &IdentNormalizer) -> Option<PlainGroups> {
    let outputs = select
        .projection
        .iter()
        .map(|item| match item {
            SelectItem::UnnamedExpr(expr) => Some((expr.clone(), None)),
            SelectItem::ExprWithAlias { expr, alias } => {
                Some((expr.clone(), Some(normalizer.normalize(alias.clone()))))
            }
            _ => None,
        })
        .collect::<Option<Vec<_>>>()?;
    let is_call = |(expr, _): &(SqlExpr, _)| matches!(expr, SqlExpr::Function(_));
    // The statistics answer a whole table's totals.
    let is_total = select.group_by.is_empty();
    if is_total && (select.predicate.is_none() || !outputs.iter().all(is_call)) {
        return None;
    }
    let keys = select
        .group_by
        .iter()
        .map(|key| match key {
            SqlExpr::Value(_) => {
                let place = usize::try_from(literal_limit(key)?).ok()?.checked_sub(1)?;
                (place < outputs.len()).then_some(GroupKey::Output(place))
            }
            SqlExpr::Identifier(name) => Some(GroupKey::Named(
                normalizer.normalize(name.clone()),
                key.clone(),
            )),
            key => Some(GroupKey::Value(key.clone())),
        })
        .collect::<Option<Vec<_>>>()?;
    Some(PlainGroups {
        table: plain_table(select.relation, normalizer)?,
        outputs,
        keys,
        predicate: select.predicate.cloned(),
        derived: None,
        order: Vec::new(),
        most: None,
    })
}

/// The columns `order_by` sorts by, when it names nothing but columns.
fn sort_keys(order_by: &OrderBy, normalizer: &IdentNormalizer) -> Option<Vec<SortKey>> {
    let columns = sort_values(order_by)?.into_iter().map(|(by, options)| {
        let SqlExpr::Identifier(column) = by else {
            return None;
        };
        let column = normalizer.normalize(column.clone());
        Some(SortKey { column, options })
    });
    columns.collect()
}

/// The values `order_by` sorts by. A direction that does not say where nulls sort
/// puts them where the planner does: as larger than every value.
fn sort_values(order_by: &OrderBy) -> Option<Vec<(&SqlExpr, SortOptions)>> {
    let OrderBy {
        kind: OrderByKind::Expressions(keys),
        interpolate: None,
    } = order_by
    else {
        return None;
    };
    keys.iter()
        .map(|key| {
            let OrderByExpr {
                expr,
                options: OrderByOptions { sort, nulls_first },
                with_fill: None,
            } = key
            else {
                return None;
            };
            let descending = match sort {
                None | Some(OrderBySort::Asc) => false,
                Some(OrderBySort::Desc) => true,
                Some(OrderBySort::Using(_)) => return None,
            };
            let options = SortOptions {
                descending,
                nulls_first: nulls_first.unwrap_or(descending),
            };
            Some((expr, options))
        })
        .collect()
}

/// `options` with every option of a `*` unset: what a bare `*` parses to,
/// its token aside.
fn plain_wildcard(options: &WildcardAdditionalOptions) -> WildcardAdditionalOptions {
    WildcardAdditionalOptions {
        wildcard_token: options.wildcard_token.clone(),
        ..WildcardAdditionalOptions::default()
    }
}

/// What `read` asks of `table`, as the planned statement returns it, or `None`
/// when it is not answered without a plan and the statement should.
///
/// `table` is opened for the statement, so the walk reads the snapshot the
/// statement would. `named` is the columns the statement may name, when it names
/// only some ([`NamedColumns`]): the predicate is read against those alone,
/// as the planner reads it against the table registered with only those.
///
/// `None` (and the statement runs, reporting its own answer or error) when:
/// - the process is over its SQL memory limit, which the statement refuses;
/// - a selected or sort column is not one the statement sees (a vector column, an
///   index-only text column, a misspelt name), or is typed as a view the
///   statement's output does not turn back into its declared type;
/// - the predicate does not plan against the table's columns, is not a
///   boolean, or holds an aggregate, window function, subquery, placeholder
///   or a function whose value is not fixed by its arguments (`now()`);
/// - the walk or the count declines ([`rows_where`](crate::supertable::Supertable::rows_where),
///   [`rows_counted`](crate::supertable::handle::SupertableReader::rows_counted)), fails, passes the
///   memory limit or is cancelled: the statement then reports that as it
///   reports its own.
pub(crate) fn read_plain(
    state: &SessionState,
    table: &OpenedTable,
    read: &PlainRead,
    named: Option<&NamedColumns>,
    cancel: &QueryCancel,
) -> Option<Vec<RecordBatch>> {
    #[cfg(test)]
    if STATEMENT_ONLY.get() {
        return None;
    }
    // A recent reading will do: `run_within_process_limit` reads the process
    // again before the walk starts.
    if past_process_limit() {
        return None;
    }
    let _span = detail_span!("sql.direct").entered();
    let batches = match read {
        PlainRead::Page(page) => read_page(state, table, page, named, cancel),
        PlainRead::Count(count) => read_count(state, table, count, named, cancel),
        PlainRead::Groups(groups) => read_groups(state, table, groups, named, cancel),
    }?;
    #[cfg(test)]
    PAGES_WALKED.set(PAGES_WALKED.get() + 1);
    Some(batches)
}

/// [`read_plain`] of a count.
fn read_count(
    state: &SessionState,
    table: &OpenedTable,
    count: &PlainCount,
    named: Option<&NamedColumns>,
    cancel: &QueryCancel,
) -> Option<Vec<RecordBatch>> {
    let OpenedTable { handle, reader, .. } = table;
    let predicate = where_condition(
        state,
        &reader.sql_schemas(),
        named,
        count.predicate.as_ref(),
    )?;
    let (reader, most) = (reader.clone(), count.most);
    let rows = answered(handle, cancel, async move {
        reader
            .rows_counted(&predicate, most, None)
            .await
            .map_err(InfinoError::from)
    })?
    .rows();
    let rows = most.map_or(rows, |most| rows.min(most));
    let field = Field::new(&count.name, DataType::Int64, false);
    let column = Int64Array::from(vec![i64::try_from(rows).ok()?]);
    RecordBatch::try_new(Arc::new(Schema::new(vec![field])), vec![Arc::new(column)])
        .ok()
        .map(|batch| vec![batch])
}

/// [`read_plain`] of groups or totals: DataFusion's own aggregate over the rows
/// the condition keeps, when they are at most [`MAX_GROUPED_ROWS`].
fn read_groups(
    state: &SessionState,
    table: &OpenedTable,
    groups: &PlainGroups,
    named: Option<&NamedColumns>,
    cancel: &QueryCancel,
) -> Option<Vec<RecordBatch>> {
    let OpenedTable { handle, reader, .. } = table;
    let schemas = reader.sql_schemas();
    let planned = GroupPlan::of(state, reader, &schemas, named, groups)?;
    let predicate = where_condition(state, &schemas, named, groups.predicate.as_ref())?;
    let (reader, task, stats) = (reader.clone(), state.task_ctx(), op_stats::current());
    let most = groups.most.map_or(usize::MAX, |most| {
        usize::try_from(most).unwrap_or(usize::MAX)
    });
    answered(handle, cancel, async move {
        let read = reader
            .every_row_where(&predicate, MAX_GROUPED_ROWS, planned.reads.inner())
            .await?;
        let Some(read) = read else {
            return Ok(None);
        };
        let answer = planned.answer(read.rows.clone(), most, task, &stats).await;
        let answer = answer.map_err(|e| InfinoError::from(QueryError::DataFusion(e)))?;
        reader.count_pruning(&read.pruned);
        Ok(Some(answer))
    })
}

/// [`PlainGroups`] over the columns it reads.
struct GroupPlan {
    /// The columns its keys and aggregates read, in the scan's types.
    reads: Arc<DFSchema>,
    keys: Vec<Expr>,
    calls: Vec<Expr>,
    /// Each output's place among the keys and then the calls, and its name.
    outputs: Vec<(usize, String)>,
    /// What the outputs are sorted by.
    order: Vec<PhysicalSortExpr>,
}

impl GroupPlan {
    /// `groups` with each expression read as the planner reads it. `None` when
    /// one does not plan, is no key or call of [`GROUPED_CALLS`], or needs more
    /// than one row's columns, and when no column is read: the statistics answer
    /// that.
    fn of(
        state: &SessionState,
        reader: &SupertableReader,
        schemas: &SqlSchemas,
        named: Option<&NamedColumns>,
        groups: &PlainGroups,
    ) -> Option<Self> {
        // Under the table's name, which the planner puts in unnamed outputs.
        let columns = scan_columns(schemas, named)?;
        let table = TableReference::bare(groups.table.as_str());
        let schema = DFSchema::try_from_qualified_schema(table, &columns).ok()?;
        let value = |expr: &SqlExpr| logical(state, expr, &schema);
        let selected = groups
            .outputs
            .iter()
            .map(|(expr, _)| value(expr))
            .collect::<Option<Vec<_>>>()?;
        let keys = groups
            .keys
            .iter()
            .map(|key| match key {
                GroupKey::Output(place) => selected.get(*place).cloned(),
                GroupKey::Named(name, expr) if schemas.scan_column(name).is_some() => value(expr),
                GroupKey::Named(name, _) => {
                    let is_named = |(_, given): &(_, Option<String>)| given.as_ref() == Some(name);
                    let place = groups.outputs.iter().position(is_named)?;
                    selected.get(place).cloned()
                }
                GroupKey::Value(expr) => value(expr),
            })
            .collect::<Option<Vec<_>>>()?;
        if !keys.iter().all(is_row_value) {
            return None;
        }
        let (mut calls, mut outputs, mut names) = (Vec::new(), Vec::new(), HashSet::new());
        for (expr, (_, given)) in selected.into_iter().zip(&groups.outputs) {
            let name = match (given, &expr) {
                (Some(given), _) => given.clone(),
                (None, Expr::Column(column)) => column.name.clone(),
                (None, expr) => expr.schema_name().to_string(),
            };
            if !names.insert(name.clone()) {
                return None;
            }
            // The planner names a `COUNT(*)` by an alias.
            let expr = expr.unalias();
            let place = match keys.iter().position(|key| *key == expr) {
                Some(place) => place,
                None if is_grouped_call(&expr) => {
                    calls.push(expr);
                    keys.len() + calls.len() - 1
                }
                None => return None,
            };
            outputs.push((place, name));
        }
        let key_count = keys.len();
        let exprs = keys.into_iter().chain(calls).map(unnormalize_col).collect();
        let (schema, mut keys) = reader.planned_over_scan(exprs).ok()??;
        let calls = keys.split_off(key_count);
        // The planner may drop a key that reads no column.
        if keys.iter().any(|key| key.column_refs().is_empty())
            || calls.iter().any(|call| takes_floats_once(call, &schema))
        {
            return None;
        }
        if schema.fields().is_empty() {
            return None;
        }
        let mut planned = Self {
            reads: schema,
            keys,
            calls,
            outputs,
            order: Vec::new(),
        };
        if !groups.order.is_empty() {
            planned.order = planned.sorted_by(state, groups)?;
        }
        Some(planned)
    }

    /// The order of `groups` over the outputs, each read as the planner reads it.
    fn sorted_by(
        &self,
        state: &SessionState,
        groups: &PlainGroups,
    ) -> Option<Vec<PhysicalSortExpr>> {
        let fields = self.outputs.iter().map(|(place, name)| {
            let output = self.keys.iter().chain(&self.calls).nth(*place)?;
            Some(Field::new(name, output.get_type(&self.reads).ok()?, true))
        });
        let outputs = Schema::new(fields.collect::<Option<Vec<_>>>()?);
        let schema = match &groups.derived {
            Some(name) => {
                DFSchema::try_from_qualified_schema(TableReference::bare(name.as_str()), &outputs)
            }
            None => DFSchema::try_from(outputs),
        };
        let schema = Arc::new(schema.ok()?);
        let context = SimplifyContext::builder().with_schema(Arc::clone(&schema));
        let simplifier = ExprSimplifier::new(context.build());
        let order = groups.order.iter().map(|(by, options)| {
            let by = match by {
                SqlExpr::Value(_) => {
                    let place = usize::try_from(literal_limit(by)?).ok()?.checked_sub(1)?;
                    (place < self.outputs.len()).then(|| Expr::from(schema.qualified_field(place)))
                }
                by => logical(state, by, &schema).filter(is_row_value),
            };
            let by = simplifier.coerce(by?, &schema);
            let by = by.and_then(|by| simplifier.simplify(by)).ok()?;
            let expr = state.create_physical_expr(by, &schema).ok()?;
            Some(PhysicalSortExpr::new(expr, *options))
        });
        order.collect()
    }

    /// The first `most` groups of `rows`, in the statement's order if it has one,
    /// as the statement returns them.
    async fn answer(
        self,
        rows: RecordBatch,
        most: usize,
        task: Arc<TaskContext>,
        stats: &Option<Arc<OpStatsCollector>>,
    ) -> Result<Vec<RecordBatch>, DataFusionError> {
        let reads = self.reads.inner();
        let mut props = ExecutionProps::new();
        props.mark_start_execution(Arc::clone(task.session_config().options()));
        let planning = PhysicalPlanningContext::default();
        let keys = self.keys.iter().enumerate().map(|(place, key)| {
            let key = create_physical_expr(key, &self.reads, &props, &planning)?;
            Ok((key, place.to_string()))
        });
        let keys = keys.collect::<Result<_, DataFusionError>>()?;
        let calls = self.calls.iter().map(|call| {
            let call = LoweredAggregateBuilder::new(call, &self.reads, reads, &props, &planning);
            call.build().map(|call| (call.aggregate, call.filter))
        });
        let (calls, filters) = calls.collect::<Result<Vec<_>, _>>()?.into_iter().unzip();
        let input = MemorySourceConfig::try_new_exec(&[vec![rows]], Arc::clone(reads), None)?;
        let grouped = Arc::new(AggregateExec::try_new(
            AggregateMode::Single,
            PhysicalGroupBy::new_single(keys),
            calls,
            filters,
            input,
            Arc::clone(reads),
        )?);
        let schema = grouped.schema();
        let outputs = self.outputs.into_iter().map(|(place, name)| {
            let output = Column::new(schema.field(place).name(), place);
            (Arc::new(output) as Arc<dyn PhysicalExpr>, name)
        });
        let mut plan: Arc<dyn ExecutionPlan> = Arc::new(ProjectionExec::try_new(
            outputs.collect::<Vec<_>>(),
            grouped,
        )?);
        let schema = plan.schema();
        let fields = schema.fields().iter().map(|field| {
            let data_type = output_type(field.data_type())?;
            Some(field.as_ref().clone().with_data_type(data_type))
        });
        let output = fields.collect::<Option<Vec<_>>>();
        let output =
            output.ok_or_else(|| DataFusionError::Internal("no output type".to_owned()))?;
        let output = Arc::new(Schema::new(output));
        if let Some(order) = LexOrdering::new(self.order) {
            let fetch = (1..usize::MAX).contains(&most).then_some(most);
            plan = Arc::new(SortExec::new(order, plan).with_fetch(fetch));
        }
        let mut left = most;
        let mut answer = Vec::new();
        for batch in collect_plan_metered(&plan, task, stats).await? {
            let batch = batch.slice(0, batch.num_rows().min(left));
            left -= batch.num_rows();
            answer.push(batch);
        }
        typed_as(&output, answer)
            .ok_or_else(|| DataFusionError::Internal("groups did not cast".to_owned()))
    }
}

/// Whether `call` takes each distinct float once, alone or in a list or struct: a
/// plan may do so by grouping them, which holds the two zeros to be one value.
fn takes_floats_once(call: &Expr, schema: &DFSchema) -> bool {
    let Expr::AggregateFunction(AggregateFunction { params, .. }) = call else {
        return false;
    };
    let is_float = |value: &Expr| !matches!(value.get_type(schema), Ok(of) if !has_float_leaf(&of));
    params.distinct && params.args.iter().any(is_float)
}

/// Whether `expr` is a call of [`GROUPED_CALLS`] over values of one row.
fn is_grouped_call(expr: &Expr) -> bool {
    let Expr::AggregateFunction(AggregateFunction { func, params }) = expr else {
        return false;
    };
    let AggregateFunctionParams {
        args,
        distinct: _,
        filter,
        order_by,
        null_treatment: None,
    } = params
    else {
        return false;
    };
    GROUPED_CALLS.contains(&func.name())
        && order_by.is_empty()
        && args.iter().chain(filter.as_deref()).all(is_row_value)
}

/// `read`'s answer, under the cancel and the memory watch a planned statement
/// runs under; `None` when it declines or fails, and the statement answers.
fn answered<T: Send + 'static>(
    handle: &SupertableHandle,
    cancel: &QueryCancel,
    read: impl Future<Output = Result<Option<T>, InfinoError>> + Send + 'static,
) -> Option<T> {
    let read = run_within_process_limit(op_stats::current(), read);
    let read = async { read.await.map_err(|e| datafusion_error(&e))? };
    match handle.block_on_query(cancel.unless_cancelled(read)) {
        Ok(answer) => answer,
        Err(error) => {
            debug!(%error, "a read without a plan failed; the statement answers");
            None
        }
    }
}

/// `predicate`, or `true` without one, as [`page_predicate`] plans it.
fn where_condition(
    state: &SessionState,
    schemas: &SqlSchemas,
    named: Option<&NamedColumns>,
    predicate: Option<&SqlExpr>,
) -> Option<Expr> {
    match predicate {
        Some(predicate) => page_predicate(state, schemas, named, predicate),
        None => Some(lit(true)),
    }
}

/// [`read_plain`] of a page.
fn read_page(
    state: &SessionState,
    table: &OpenedTable,
    page: &PlainPage,
    named: Option<&NamedColumns>,
    cancel: &QueryCancel,
) -> Option<Vec<RecordBatch>> {
    let OpenedTable { handle, reader, .. } = table;
    let schemas = reader.sql_schemas();
    let scan = schemas.scan();
    let columns: Vec<OutputColumn> = match &page.columns {
        Some(columns) => columns.clone(),
        None => scan
            .fields()
            .iter()
            .map(|field| OutputColumn {
                column: field.name().clone(),
                name: field.name().clone(),
            })
            .collect(),
    };
    let fields = columns
        .iter()
        .map(|OutputColumn { column, name }| {
            let field = scan.field(schemas.scan_column(column)?).clone();
            let data_type = output_type(field.data_type())?;
            Some(Arc::new(field.with_data_type(data_type).with_name(name)))
        })
        .collect::<Option<Vec<_>>>()?;
    let output: SchemaRef = Arc::new(Schema::new(fields));
    let sorts_by = |key: &SortKey| schemas.scan_column(&key.column).is_some();
    if !page.order.iter().all(sorts_by) {
        return None;
    }
    let predicate = where_condition(state, &schemas, named, page.predicate.as_ref())?;
    let (walked, reader, limit) = (handle.clone(), reader.clone(), page.limit);
    let order = page.order.clone();
    let batches = answered(handle, cancel, async move {
        let columns: Vec<&str> = columns.iter().map(|c| c.column.as_str()).collect();
        walked
            .rows_where(&reader, &predicate, &order, limit, &columns)
            .await
            .map_err(InfinoError::from)
    })?;
    typed_as(&output, batches)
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
    let schema = DFSchema::try_from(scan_columns(schemas, named)?).ok()?;
    let predicate = logical(state, predicate, &schema)?;
    is_row_condition(&predicate, &schema).then_some(predicate)
}

/// The scan's columns the statement may name: building the schema of every
/// column of a wide table, for each statement, costs more than the page.
fn scan_columns(schemas: &SqlSchemas, named: Option<&NamedColumns>) -> Option<Schema> {
    let scan = schemas.scan();
    match named {
        Some(named) => scan.project(&schemas.scan_columns_named(named.iter())).ok(),
        None => Some(scan.as_ref().clone()),
    }
}

/// `expr` read over `schema`, before its types are coerced.
fn logical(state: &SessionState, expr: &SqlExpr, schema: &DFSchema) -> Option<Expr> {
    let expr = ExprWithAlias {
        expr: expr.clone(),
        alias: None,
    };
    state.create_logical_expr_from_sql_expr(expr, schema).ok()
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
    use std::{mem, slice::from_ref, thread};

    use arrow::{
        array::AsArray,
        compute::{SortColumn, concat_batches, lexsort_to_indices, take_record_batch},
    };
    use arrow_array::{
        Array, ArrayRef, BooleanArray, Decimal128Array, DictionaryArray, Float32Array,
        Float64Array, Int32Array, Int64Array, LargeStringArray, ListArray, StringArray,
        TimestampMillisecondArray, UInt64Array,
        builder::{LargeStringBuilder, ListBuilder},
        types::{Float64Type, Int64Type},
    };
    use arrow_schema::{Field, TimeUnit};
    use datafusion::{
        common::{Column, ScalarValue},
        datasource::provider_as_source,
        functions::datetime::expr_fn::now,
        functions_aggregate::expr_fn::sum,
        logical_expr::{LogicalPlanBuilder, in_subquery},
        prelude::col,
        sql::unparser::Unparser,
    };
    use proptest::test_runner::{Config, TestRunner};
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    use tempfile::TempDir;

    use super::*;
    use crate::{
        Analyzer, ColumnIndex, Consistency, FtsField,
        catalog::{
            ConnectOptions, Connection, IndexSpec, MAX_PREDICATE_CONNECTIVES, Supertable, connect,
            connect_with,
        },
        config::OptimizeOptions,
        runtime_metrics::op_stats::with_op_stats,
        supertable::{
            query::{
                provider::walk_probe,
                sql::{COUNTS_WALKED, MAX_SORTED_ROWS},
            },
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

    /// An ordered page first checks that its table's statistics stay kept, which
    /// a lazily read manifest does not say.
    #[test]
    fn an_ordered_page_of_a_lazy_manifest_is_planned() {
        let (conn, dir) = catalog();
        let lazy = ConnectOptions::new().with_lazy_manifest(true);
        let lazy = connect_with(dir.path().to_str().expect("utf8 path"), lazy).expect("connect");
        let ordered = "SELECT n FROM t WHERE n > 3 ORDER BY n LIMIT 5";
        for conn in [&conn, &lazy] {
            conn.query_sql("SELECT n FROM t ORDER BY s LIMIT 1")
                .expect("open");
        }
        assert!(walked_as_planned(&conn, ordered), "{ordered}: walked");
        assert!(!walked_as_planned(&lazy, ordered), "{ordered}: planned");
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

    /// Groups and totals answer as their statements where a name, a key or an
    /// empty table is easy to read wrongly.
    #[test]
    fn groups_and_totals_read_as_the_statement() {
        let (conn, _dir) = catalog();
        for table in ["t", "big"] {
            let every = format!("SELECT * FROM {table} ORDER BY n");
            conn.query_sql(&every).expect("open");
        }
        for (direct, sql) in [
            // The table's own column comes before an output name, unlike in ORDER BY.
            (
                false,
                "SELECT n % 10 AS late, COUNT(*) AS c FROM t WHERE n < 40 GROUP BY late",
            ),
            (
                true,
                "SELECT late AS k, MAX(n % 10) AS n, COUNT(*) AS c FROM t GROUP BY k",
            ),
            (
                false,
                "SELECT n AS k, SUM(n) AS s FROM t WHERE n < 40 GROUP BY n % 10",
            ),
            // No rows give no group, but a total gives one row.
            (
                false,
                "SELECT 'all' AS k, COUNT(*) AS c FROM t WHERE n < 0 GROUP BY 1",
            ),
            (false, "SELECT 'all' AS k, COUNT(*) AS c FROM t GROUP BY 1"),
            (
                true,
                "SELECT COUNT(*) AS c, SUM(n) AS a, MIN(s) AS b FROM t WHERE n < 0",
            ),
            (true, "SELECT s, SUM(n) AS a FROM t WHERE n < 0 GROUP BY s"),
            (true, "SELECT COUNT(n) AS c FROM t WHERE n < 9 LIMIT 0"),
            // A key not selected, one selected twice, one read as a view, none but keys.
            (true, "SELECT COUNT(*) AS c FROM t GROUP BY s"),
            (
                true,
                "SELECT s AS a, s AS b, COUNT(s) AS c, MIN(ls) AS d FROM t GROUP BY s",
            ),
            (
                true,
                "SELECT b, f IS NULL AS e, SUM(late) AS a, MAX(s) AS d FROM t GROUP BY 1, 2",
            ),
            (
                true,
                "SELECT s, SUM(n) FILTER (WHERE b) AS a, COUNT(DISTINCT b) AS c FROM t GROUP BY s",
            ),
            (true, "SELECT s, b FROM t GROUP BY s, b"),
            // Outputs the statement leaves unnamed.
            (
                true,
                "SELECT s, COUNT(*), SUM(n), AVG(n + 1), MIN(ls) FROM t GROUP BY s",
            ),
            (
                true,
                "SELECT n % 10, SUM(CASE WHEN n > 5 THEN n ELSE 0 END) FROM t GROUP BY n % 10",
            ),
            (
                true,
                "SELECT FLOOR(f / 2), COUNT(DISTINCT b), SUM(n) FILTER (WHERE b) FROM t GROUP BY 1",
            ),
            // Values a plan simplifies, and one that reads no column once it is.
            (
                true,
                "SELECT s, SUM(late + 1), SUM(late + 2), SUM(late), SUM(n * 0) FROM t GROUP BY s",
            ),
            (
                true,
                "SELECT COALESCE(late, 1), COUNT(n) FILTER (WHERE true) FROM t GROUP BY 1",
            ),
            (
                true,
                "SELECT s, SUM(1), COUNT(NULLIF(n, n)) FROM t GROUP BY s",
            ),
            (false, "SELECT b OR true AS k, COUNT(*) FROM t GROUP BY 1"),
            // Each fails, or not, as its statement does.
            (false, "SELECT s, n, COUNT(*) AS c FROM t GROUP BY s"),
            (
                false,
                "SELECT 1 / (n - n) AS k, COUNT(*) AS c FROM t GROUP BY 1",
            ),
            (false, "SELECT s, COUNT(*) AS s FROM t GROUP BY 1"),
            (false, "SELECT s, COUNT(*) AS c FROM t GROUP BY 3"),
            (false, "SELECT SUM(n) AS k FROM t GROUP BY k"),
            // Left to the planner: a filter on the groups, other functions.
            (
                false,
                "SELECT s, COUNT(*) AS c FROM t GROUP BY s HAVING COUNT(*) > 1",
            ),
            (false, "SELECT s, MEDIAN(n) AS m FROM t GROUP BY s"),
            (false, "SELECT s, SUM(n) + 1 AS m FROM t GROUP BY s"),
            (false, "SELECT s, COUNT(*) AS c FROM t GROUP BY ROLLUP (s)"),
            (false, "SELECT MAX(n) AS a FROM big"),
        ] {
            assert_eq!(walked_as_planned_in(&conn, sql, false), direct, "{sql}");
        }
        // Which groups a limit keeps is not set, but how many is.
        let limited = conn.query_sql("SELECT s, COUNT(*) AS c FROM t GROUP BY s LIMIT 4");
        let rows: usize = limited
            .expect("answer")
            .iter()
            .map(RecordBatch::num_rows)
            .sum();
        assert_eq!(rows, 4);
    }

    /// [`walked_as_planned_in`] of groups or totals, whose order leaves no two
    /// groups equal. The planned schema says a
    /// total holds no null when statistics answer some of it, which the rows read
    /// here cannot tell: every column of a total is compared as nullable.
    fn grouped_as_planned(conn: &Connection, sql: &str) -> bool {
        if sql.contains(" GROUP BY ") {
            return walked_as_planned_in(conn, sql, sql.contains(" ORDER BY "));
        }
        let nullable = |rows: Vec<RecordBatch>| {
            let schema = rows[0].schema();
            let fields = schema
                .fields()
                .iter()
                .map(|field| field.as_ref().clone().with_nullable(true));
            let schema = Schema::new(fields.collect::<Vec<_>>());
            RecordBatch::try_new(Arc::new(schema), rows[0].columns().to_vec()).expect("nullable")
        };
        let before = pages_walked();
        let got = conn.query_sql(sql);
        let walked = pages_walked() > before;
        match (got, statement_only(|| conn.query_sql(sql))) {
            (Ok(got), Ok(want)) => assert_eq!(nullable(got), nullable(want), "{sql}"),
            (got, want) => assert!(got.is_err() && want.is_err(), "{sql}: {got:?} / {want:?}"),
        }
        walked
    }

    /// Groups in an order answer as their statements, whichever names the order
    /// reads and whichever table they come from.
    #[test]
    fn sorted_groups_read_as_the_statement() {
        let (conn, _dir) = catalog();
        conn.query_sql("SELECT * FROM t ORDER BY n").expect("open");
        for (direct, sql) in [
            (
                true,
                "SELECT s, COUNT(*) AS c FROM t GROUP BY s ORDER BY c DESC, s LIMIT 3",
            ),
            (
                true,
                "SELECT s, COUNT(*) AS c FROM t GROUP BY s ORDER BY 2, 1 DESC",
            ),
            (
                true,
                "SELECT s, COUNT(*) FROM t GROUP BY s ORDER BY s NULLS FIRST LIMIT 0",
            ),
            // An output name comes before the table's own column.
            (
                true,
                "SELECT n % 10 AS late, SUM(n) AS n FROM t GROUP BY 1 ORDER BY late LIMIT 4",
            ),
            (
                true,
                "SELECT n % 10 AS k, MIN(-n) AS n FROM t GROUP BY 1 ORDER BY n, k",
            ),
            (
                true,
                "SELECT SUM(n) AS a FROM t WHERE n > 3 ORDER BY a LIMIT 1",
            ),
            // What is no output, or a value of several, is left to the planner.
            (
                false,
                "SELECT s, COUNT(*) AS c FROM t GROUP BY s ORDER BY COUNT(*), s",
            ),
            (
                false,
                "SELECT s, COUNT(*) AS c FROM t GROUP BY s ORDER BY c + 1, s",
            ),
            (false, "SELECT COUNT(*) AS c FROM t GROUP BY s ORDER BY s"),
            (
                false,
                "SELECT s, COUNT(*) AS c FROM t GROUP BY s ORDER BY 3",
            ),
            (
                false,
                "SELECT s, COUNT(*) AS c FROM t GROUP BY s ORDER BY s LIMIT 3 OFFSET 1",
            ),
            // Groups of a derived table.
            (
                true,
                "SELECT * FROM (SELECT s AS k0, COUNT(*) AS c, SUM(n) FROM t WHERE TRUE GROUP BY 1) t \
                    ORDER BY (k0 IS NULL), k0 LIMIT 5",
            ),
            (
                true,
                "SELECT * FROM (SELECT s, COUNT(*) AS c FROM t GROUP BY s) x \
                    ORDER BY x.c % 7 DESC, length(s) DESC NULLS LAST, x.s",
            ),
            (
                true,
                "SELECT * FROM (SELECT s, MAX(n) AS \"C\" FROM t GROUP BY s) \"X\" \
                    ORDER BY \"X\".\"C\" DESC, S LIMIT 9",
            ),
            (
                true,
                "SELECT * FROM (SELECT n % 10 AS late, f AS n FROM t GROUP BY 1, 2) x ORDER BY 2, late",
            ),
            (
                true,
                "SELECT * FROM (SELECT SUM(n) FROM t WHERE n > 3) x LIMIT 1",
            ),
            (
                true,
                "SELECT * FROM (SELECT s, COUNT(*) AS c FROM t GROUP BY s) \"x.y\" \
                    ORDER BY NVL2(s, 1, 0), arrow_cast(c, 'Int32') DESC, \"x.y\".s LIMIT 3",
            ),
            // Two outputs with each other's column names.
            (
                true,
                "SELECT s AS b, b AS s, SUM(n) FROM t GROUP BY 1, 2 ORDER BY s, b DESC",
            ),
            (
                true,
                "SELECT * FROM (SELECT s, COUNT(*) AS c FROM t WHERE n < 0 GROUP BY s) x ORDER BY c",
            ),
            (
                false,
                "SELECT * FROM (SELECT s, COUNT(*) AS c FROM t GROUP BY s) x ORDER BY late",
            ),
            (
                false,
                "SELECT * FROM (SELECT s, COUNT(*) AS c FROM t GROUP BY s) x ORDER BY t.s",
            ),
            (
                false,
                "SELECT * FROM (SELECT s, COUNT(*) FROM t GROUP BY s) x ORDER BY COUNT(*), s",
            ),
            (
                false,
                "SELECT * FROM (SELECT s, COUNT(*) AS c FROM t GROUP BY s ORDER BY s LIMIT 3) x ORDER BY s",
            ),
            (
                false,
                "SELECT * FROM (SELECT s, COUNT(*) AS c FROM t GROUP BY s) x (a, b) ORDER BY a",
            ),
            (
                false,
                "SELECT * FROM (SELECT s, COUNT(*) AS c FROM t GROUP BY s) x WHERE c > 2 ORDER BY s",
            ),
            (
                false,
                "SELECT s FROM (SELECT s, COUNT(*) AS c FROM t GROUP BY s) x ORDER BY s",
            ),
        ] {
            assert_eq!(grouped_as_planned(&conn, sql), direct, "{sql}");
        }
    }

    /// Values of every kind, over several files, group and total as the statement
    /// has them, from a table with capitals in its name.
    #[test]
    fn groups_of_every_type_read_as_the_statement() {
        const ROWS: i64 = 40;
        const FILES: i64 = 3;
        let odd = [0.0, -0.0, f64::NAN, -f64::NAN, f64::INFINITY, 1.5];
        let ns = || 0..ROWS * FILES;
        let some = |n: i64| n % 5 != 0;
        let columns: [(&str, ArrayRef); 9] = [
            (
                "U64",
                Arc::new(UInt64Array::from_iter(
                    ns().map(|n| some(n).then_some(u64::MAX - n as u64 % 7)),
                )),
            ),
            (
                "F32",
                Arc::new(Float32Array::from_iter(
                    ns().map(|n| some(n).then_some(odd[n as usize % 6] as f32)),
                )),
            ),
            (
                "F64",
                Arc::new(Float64Array::from_iter(
                    ns().map(|n| some(n).then_some(odd[n as usize % 6])),
                )),
            ),
            (
                "Zeros",
                Arc::new(Float64Array::from_iter(ns().map(|n| {
                    some(n).then_some([0.0, -0.0, 1.5, 2.5][n as usize % 4])
                }))),
            ),
            (
                "Lists",
                Arc::new(ListArray::from_iter_primitive::<Float64Type, _, _>(
                    ns().map(|n| some(n).then(|| [Some([0.0, -0.0, 1.5, 2.5][n as usize % 4])])),
                )),
            ),
            (
                "Money",
                Arc::new(
                    Decimal128Array::from_iter(
                        ns().map(|n| some(n).then_some(n as i128 % 9 * 101)),
                    )
                    .with_precision_and_scale(20, 3)
                    .expect("decimal"),
                ),
            ),
            (
                "At",
                Arc::new(
                    TimestampMillisecondArray::from_iter(
                        ns().map(|n| some(n).then_some(n * 1_800_000)),
                    )
                    .with_timezone("America/New_York"),
                ),
            ),
            (
                "Text",
                Arc::new(StringArray::from_iter(
                    ns().map(|n| some(n).then(|| format!("é{}", n % 6))),
                )),
            ),
            (
                "Flag",
                Arc::new(BooleanArray::from_iter(
                    ns().map(|n| some(n).then_some(n % 2 == 0)),
                )),
            ),
        ];
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let mut direct = 0;
        for (name, values) in columns {
            let schema: SchemaRef = Arc::new(Schema::new(vec![
                Field::new("n", DataType::Int64, false),
                Field::new("v", values.data_type().clone(), true),
            ]));
            let table = conn
                .create_table(name, Arc::clone(&schema), IndexSpec::new())
                .expect("create");
            for file in 0..FILES {
                let at = file * ROWS;
                let columns: Vec<ArrayRef> = vec![
                    Arc::new(Int64Array::from_iter_values(at..at + ROWS)),
                    values.slice(at as usize, ROWS as usize),
                ];
                let rows = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
                table.append(&rows, None).expect("append");
            }
            conn.query_sql(&format!("SELECT * FROM \"{name}\" ORDER BY n"))
                .expect("open");
            for sql in [
                "SELECT v, COUNT(*) AS c FROM \"T\" GROUP BY v",
                "SELECT v AS k, COUNT(v), MIN(v), MAX(v) FROM \"T\" GROUP BY 1",
                "SELECT v AS k, COUNT(*) FROM \"T\" GROUP BY 1 ORDER BY k DESC LIMIT 3",
                "SELECT n % 4 AS k, MAX(v) AS m FROM \"T\" GROUP BY 1 ORDER BY m, k",
                "SELECT n % 4, MIN(v), MAX(\"T\".v), COUNT(DISTINCT v) FROM \"T\" GROUP BY 1",
                "SELECT COUNT(DISTINCT v) FROM \"T\" WHERE n > 1",
                "SELECT COUNT(DISTINCT struct(v)) FROM \"T\" WHERE n > 1",
                "SELECT MIN(v), COUNT(DISTINCT v) FROM \"T\" WHERE n > 1",
                "SELECT SUM(v), AVG(v) FROM \"T\" WHERE n > 1",
                "SELECT CAST(v AS TEXT) AS k, COUNT(*) AS c FROM \"T\" GROUP BY 1",
                "SELECT NVL2(v, 'some', 'none') AS k, COUNT(*) AS c FROM \"T\" GROUP BY 1",
                "SELECT v IS NULL AS k, MAX(v) AS c FROM \"T\" WHERE v IS NOT NULL GROUP BY 1",
            ] {
                let sql = sql.replace("\"T\"", &format!("\"{name}\""));
                direct += u32::from(grouped_as_planned(&conn, &sql));
            }
        }
        // All but the sums of what has none and the distinct floats.
        assert!(direct >= 55, "{direct} read directly");
    }

    /// Groups of more rows than are grouped without a plan, all found by an index,
    /// are the statement's, and those of fewer are read directly.
    #[test]
    fn groups_of_many_found_rows_are_the_statements() {
        const ROWS: i64 = 100_000;
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("k", DataType::LargeUtf8, false),
        ]));
        let indexes = IndexSpec::new().fts(FtsField::new("k").analyzer("keyword"));
        let table = conn
            .create_table("events", Arc::clone(&schema), indexes)
            .expect("create");
        let word = |n: i64| match (n % 20, n % 25) {
            (0, _) => "many",
            (_, 1) => "few",
            _ => "other",
        };
        for ns in [0..ROWS / 2, ROWS / 2..ROWS] {
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from_iter_values(ns.clone())),
                Arc::new(LargeStringArray::from_iter_values(ns.map(word))),
            ];
            let rows = RecordBatch::try_new(Arc::clone(&schema), columns).expect("rows");
            table.append(&rows, None).expect("append");
        }
        conn.query_sql("SELECT n FROM events ORDER BY n LIMIT 1")
            .expect("open");
        for (direct, filter) in [
            (false, "k = 'many'"),
            (true, "k = 'few'"),
            (true, "k = 'few' AND n < 60000"),
            (false, "n < 4097"),
        ] {
            for sql in [
                format!("SELECT n % 10, COUNT(*), SUM(n) FROM events WHERE {filter} GROUP BY 1"),
                format!("SELECT COUNT(n), MAX(n) FROM events WHERE {filter}"),
            ] {
                assert_eq!(grouped_as_planned(&conn, &sql), direct, "{sql}");
            }
        }
        // As many rows as are grouped, and one more, of a table with no index to ask.
        for (rows, direct) in [
            (MAX_GROUPED_ROWS as i64, true),
            (MAX_GROUPED_ROWS as i64 + 1, false),
        ] {
            let name = format!("of_{rows}");
            let schema: SchemaRef =
                Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
            let table = conn
                .create_table(&name, Arc::clone(&schema), IndexSpec::new())
                .expect("create");
            let ns: ArrayRef = Arc::new(Int64Array::from_iter_values(0..rows));
            let batch = RecordBatch::try_new(schema, vec![ns]).expect("rows");
            table.append(&batch, None).expect("append");
            conn.query_sql(&format!("SELECT n FROM {name} ORDER BY n LIMIT 1"))
                .expect("open");
            let sql = format!("SELECT n % 10, SUM(n) FROM {name} GROUP BY 1");
            assert_eq!(grouped_as_planned(&conn, &sql), direct, "{sql}");
        }
    }

    /// The columns read to group are held against the connection's budget: within
    /// the limit of a read but past the budget, the statement answers.
    #[test]
    fn groups_past_the_budget_are_the_statements() {
        const ROWS: usize = 400;
        const TEXT_BYTES: usize = 8 * 1024;
        let dir = TempDir::new().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path");
        let ns: ArrayRef = Arc::new(Int64Array::from_iter_values(0..ROWS as i64));
        let texts: ArrayRef = Arc::new(LargeStringArray::from_iter_values(
            (0..ROWS).map(|n| format!("{n:0>TEXT_BYTES$}")),
        ));
        let rows = RecordBatch::try_from_iter([("n", ns), ("s", texts)]).expect("rows");
        connect(uri)
            .expect("connect")
            .create_table("t", rows.schema(), IndexSpec::new())
            .expect("create")
            .append(&rows, None)
            .expect("append");
        for (budget, direct) in [(1 << 26, true), (1 << 20, false)] {
            let options = ConnectOptions::new().with_connection_memory_budget_bytes(budget);
            let conn = connect_with(uri, options).expect("connect");
            // The first ask opens the file.
            conn.query_sql("SELECT n FROM t LIMIT 1").expect("open");
            for (sql, direct) in [
                ("SELECT n % 2 AS k, COUNT(*) AS c FROM t GROUP BY 1", true),
                ("SELECT n % 2 AS k, COUNT(s) AS c FROM t GROUP BY 1", direct),
            ] {
                let before = pages_walked();
                // The statement may pass the budget too; only the way is checked.
                let _ = conn.query_sql(sql);
                assert_eq!(pages_walked() > before, direct, "{budget} bytes: {sql}");
            }
        }
    }

    /// Random keys, aggregates and conditions over the rows of several files, some
    /// deleted, answer as their statements.
    #[test]
    fn random_groups_read_as_the_statement() {
        const KEYS: [&str; 10] = [
            "s",
            "b",
            "late",
            "n % 7",
            "z",
            "FLOOR(f / 0.5) * 0.5",
            "date_trunc('hour', at)",
            "CASE WHEN n > 200 THEN 'high' WHEN n > 90 THEN s END",
            "at IS NULL",
            "CAST(n AS DOUBLE) / 64",
        ];
        const CALLS: [&str; 13] = [
            "COUNT(*)",
            "COUNT(s)",
            "SUM(n)",
            "SUM(f)",
            "AVG(f)",
            "AVG(n)",
            "MIN(s)",
            "MAX(at)",
            "MIN(f)",
            "COUNT(DISTINCT s)",
            "COUNT(DISTINCT z)",
            "SUM(CASE WHEN b THEN n ELSE 1 END)",
            "MAX(n) FILTER (WHERE n % 3 = 0)",
        ];
        const CONDITIONS: [&str; 6] = [
            "n >= 0",
            "n % 5 <> 0",
            "s = 'v3'",
            "f >= 1.0 AND b",
            "at IS NOT NULL",
            "n < 0",
        ];
        const ROWS: i64 = 150;
        const FILES: i64 = 3;
        const HALF_HOUR_MS: i64 = 1_800_000;
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("late", DataType::Int32, true),
            Field::new("s", DataType::LargeUtf8, true),
            Field::new("b", DataType::Boolean, true),
            Field::new("f", DataType::Float64, true),
            Field::new("z", DataType::Float64, true),
            Field::new("at", DataType::Timestamp(TimeUnit::Millisecond, None), true),
        ]));
        let spec = IndexSpec::new().fts(FtsField::new("s").analyzer("keyword"));
        let table = conn
            .create_table("t", Arc::clone(&schema), spec)
            .expect("create");
        for file in 0..FILES {
            let ns = || file * ROWS..(file + 1) * ROWS;
            let present = |n: &i64, every: i64| n % every != 0;
            let zeros = [0.0, -0.0, f64::NAN, 1.5];
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from_iter_values(ns())),
                Arc::new(Int32Array::from_iter(
                    ns().map(|n| present(&n, 4).then_some((n % 9) as i32)),
                )),
                Arc::new(LargeStringArray::from_iter(
                    ns().map(|n| present(&n, 6).then(|| format!("v{}", n % 11))),
                )),
                Arc::new(BooleanArray::from_iter(
                    ns().map(|n| present(&n, 3).then_some(n % 2 == 0)),
                )),
                // Quarters, whose sums are exact in any order.
                Arc::new(Float64Array::from_iter(
                    ns().map(|n| present(&n, 7).then_some((n % 40) as f64 / 4.0)),
                )),
                Arc::new(Float64Array::from_iter(ns().map(|n| {
                    present(&n, 5).then_some(zeros[n as usize % zeros.len()])
                }))),
                Arc::new(TimestampMillisecondArray::from_iter(
                    ns().map(|n| present(&n, 8).then_some(n * HALF_HOUR_MS)),
                )),
            ];
            let rows = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
            table.append(&rows, None).expect("append");
        }
        table
            .delete((col("n") % lit(13_i64)).eq(lit(1_i64)))
            .expect("delete");
        let direct = Cell::new(0u32);
        let statement = (
            proptest::sample::subsequence(KEYS.to_vec(), 0..=3),
            proptest::sample::subsequence(CALLS.to_vec(), 1..=4),
            proptest::sample::select(CONDITIONS.to_vec()),
            // Whether of a derived table, what of its outputs it sorts by, and a limit.
            proptest::option::of((
                proptest::bool::ANY,
                proptest::collection::vec((0..6usize, 0..4usize), 0..3),
                proptest::option::of(0..12u32),
            )),
        );
        let mut runner = TestRunner::new(Config {
            cases: 200,
            failure_persistence: None,
            ..Config::default()
        });
        runner
            .run(&statement, |(keys, calls, condition, order)| {
                let selected = keys.iter().chain(&calls).enumerate();
                let selected: Vec<String> = selected.map(|(i, e)| format!("{e} AS c{i}")).collect();
                let places: Vec<String> = (1..=keys.len()).map(|place| place.to_string()).collect();
                let by = match places.is_empty() {
                    true => String::new(),
                    false => format!(" GROUP BY {}", places.join(", ")),
                };
                let selected = selected.join(", ");
                let mut sql = format!("SELECT {selected} FROM t WHERE {condition}{by}");
                if let Some((is_derived, sorts, limit)) = order {
                    let sorts = sorts.iter().map(|(output, way)| {
                        let output = output % (keys.len() + calls.len());
                        match (way, is_derived) {
                            (0, _) => format!("c{output}"),
                            (1, _) => format!("{} DESC", output + 1),
                            (2, true) => format!("(x.c{output} IS NULL) DESC"),
                            _ => format!("c{output} DESC NULLS LAST"),
                        }
                    });
                    // Every key last, so no two groups are equal.
                    let keys = (0..keys.len().max(1)).map(|key| format!("c{key}"));
                    let sorts = sorts.chain(keys).collect::<Vec<_>>().join(", ");
                    if is_derived {
                        sql = format!("SELECT * FROM ({sql}) x");
                    }
                    let limit = limit.map_or(String::new(), |limit| format!(" LIMIT {limit}"));
                    sql = format!("{sql} ORDER BY {sorts}{limit}");
                }
                direct.set(direct.get() + u32::from(grouped_as_planned(&conn, &sql)));
                Ok(())
            })
            .expect("every statement answers alike");
        assert!(direct.get() > 100, "{} read directly", direct.get());
    }

    /// Times with a zone, and floats with both zeros, NaNs and infinities, come
    /// back filtered and in order as the statement has them, types included.
    #[test]
    fn zoned_times_and_odd_floats_read_as_the_statement() {
        const ROWS: usize = 60;
        const HOUR_MS: i64 = 3_600_000;
        let floats = [
            Some(0.0),
            Some(-0.0),
            Some(f64::NAN),
            Some(-f64::NAN),
            None,
            Some(f64::INFINITY),
            Some(f64::NEG_INFINITY),
            Some(1.5),
            Some(-1.5),
        ];
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        for (table, zone) in [("utc", "UTC"), ("east", "+05:30"), ("west", "-08:00")] {
            let at = TimestampMillisecondArray::from_iter(
                (0..ROWS).map(|n| (n % 7 != 0).then_some(n as i64 * HOUR_MS)),
            )
            .with_timezone(zone);
            let at_type = DataType::Timestamp(TimeUnit::Millisecond, Some(zone.into()));
            let lists = ListArray::from_iter_primitive::<Float64Type, _, _>(
                (0..ROWS).map(|n| (n % 7 != 0).then(|| [floats[n % floats.len()]])),
            );
            let schema: SchemaRef = Arc::new(Schema::new(vec![
                Field::new("n", DataType::Int64, false),
                Field::new("at", at_type, true),
                Field::new("f", DataType::Float64, true),
                Field::new("g", DataType::Float64, true),
                Field::new("l", lists.data_type().clone(), true),
            ]));
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from_iter_values(0..ROWS as i64)),
                Arc::new(at),
                Arc::new(Float64Array::from_iter(
                    (0..ROWS).map(|n| floats[n % floats.len()]),
                )),
                Arc::new(Float64Array::from_iter(
                    (0..ROWS).map(|n| floats[n * n % floats.len()]),
                )),
                Arc::new(lists),
            ];
            let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
            conn.create_table(table, schema, IndexSpec::new())
                .expect("create")
                .append(&batch, None)
                .expect("append");
            let ordered = |condition: &str, key: &str, way: &str| {
                let sql = format!(
                    "SELECT n, at, f FROM {table} WHERE {condition} ORDER BY {key} {way}, n LIMIT 9"
                );
                walked_as_planned(&conn, &sql)
            };
            let ways = ["ASC", "DESC NULLS LAST"];
            for condition in [
                "true",
                "at >= '1970-01-02T00:00:00Z'",
                "at < '1970-01-02 03:00:00'",
                "at = TIMESTAMP '1970-01-01T05:00:00Z'",
                "at IS NULL",
                "f > 1.0",
                "f < 0.0",
                "f >= 0.0 AND f <= 0.0",
                "f BETWEEN -0.0 AND 0.0",
                "NOT (f < 0.0 OR f > 0.0)",
                "f = 0.0",
                "f = -0.0",
                "n > 3 AND f = 0.0",
                "NOT (f <> 0.0)",
                "f IN (0.0)",
                "f IN (-0.0, 1.5)",
                "f = 0.0 OR f = 0.0",
                "f IS NOT DISTINCT FROM 0.0",
                "f = g",
                "n = f",
                "l = make_array(0.0)",
                "l = make_array(-0.0)",
                "f = CAST('NaN' AS DOUBLE)",
            ] {
                let names_f = condition.contains('f');
                let page = format!("SELECT n, at, f FROM {table} WHERE {condition} LIMIT 100");
                assert!(walked_as_planned(&conn, &page), "{page}");
                let kept = conn.query_sql(&page).expect("page");
                let zeros: HashSet<bool> = kept
                    .iter()
                    .flat_map(|rows| rows.column(2).as_primitive::<Float64Type>().iter())
                    .flatten()
                    .filter(|&f| f == 0.0)
                    .map(f64::is_sign_negative)
                    .collect();
                let splits_zeros = names_f && zeros.len() == 2;
                let compares_columns = ["f = g", "n = f"].contains(&condition);
                let walked = !splits_zeros && !compares_columns;
                for way in ways {
                    // Every order here ends in `n`.
                    let n_is_free = condition != "n = f";
                    assert_eq!(ordered(condition, "at", way), n_is_free, "{condition}");
                    assert_eq!(ordered(condition, "f", way), walked, "{condition}");
                    assert_eq!(ordered(condition, "f, g", way), walked, "{condition}");
                    assert_eq!(ordered(condition, "g DESC, f", way), walked, "{condition}");
                    let names_g = condition == "f = g";
                    assert_eq!(
                        ordered(condition, "g", way),
                        n_is_free && !names_g,
                        "{condition}"
                    );
                    let names_l = condition.starts_with('l');
                    assert_eq!(
                        ordered(condition, "l", way),
                        n_is_free && !names_l,
                        "{condition}"
                    );
                }
            }
        }
    }

    /// A plan drops a sort by a column its condition fixes, also where rounding
    /// makes several values fit it: such a page is the statement's. One that
    /// only compares the column is walked, and so is one sorted by a text or a
    /// list that a function reads.
    #[test]
    fn a_sort_column_fixed_by_arithmetic_is_ordered_as_the_statement() {
        const ROWS: i64 = 40;
        let floats = [1.0, 1.0 + f64::EPSILON, 0.0, -0.0, 3.0];
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let float = |n: i64| floats[n as usize % floats.len()];
        let keys = Int32Array::from_iter_values((0..ROWS as i32).map(|n| n % 5));
        let coded = DictionaryArray::new(keys, Arc::new(Float64Array::from(floats.to_vec())));
        let prices = Decimal128Array::from_iter_values((0..ROWS as i128).map(|n| n * 11 % 7))
            .with_precision_and_scale(10, 1)
            .expect("decimals");
        let mut tags = ListBuilder::new(LargeStringBuilder::new());
        for n in 0..ROWS {
            tags.values().append_value(format!("t{}", n % 3));
            tags.append(true);
        }
        let columns: Vec<(&str, ArrayRef)> = vec![
            ("n", Arc::new(Int64Array::from_iter_values(0..ROWS))),
            (
                "i",
                Arc::new(Int64Array::from_iter_values((0..ROWS).map(|n| n * 7 % 4))),
            ),
            (
                "f",
                Arc::new(Float64Array::from_iter_values((0..ROWS).map(float))),
            ),
            ("d", Arc::new(coded)),
            (
                "half",
                Arc::new(Float32Array::from_iter_values(
                    (0..ROWS).map(|n| float(n) as f32),
                )),
            ),
            (
                "small",
                Arc::new(Int32Array::from_iter_values(
                    (0..ROWS as i32).map(|n| n * 3 % 5),
                )),
            ),
            ("price", Arc::new(prices)),
            (
                "s",
                Arc::new(LargeStringArray::from_iter_values(
                    (0..ROWS).map(|n| format!("s{}", n * 3 % 7)),
                )),
            ),
            ("tags", Arc::new(tags.finish())),
        ];
        let rows = RecordBatch::try_from_iter(columns).expect("rows");
        conn.create_table("sums", rows.schema(), IndexSpec::new())
            .expect("create")
            .append(&rows, None)
            .expect("append");
        conn.query_sql("SELECT n FROM sums LIMIT 1").expect("open");
        for (condition, key, walked) in [
            ("f + 1.0 = 2.0", "f", false),
            ("i + 1e16 = 1e16", "i", false),
            ("CAST(i AS DOUBLE) + 1e16 <= 1e16 AND i >= 0", "i", false),
            ("f + 1.0 = 2.0", "i", true),
            ("i = 2 OR i > 2", "i", true),
            // 2^53 and 2^53 + 1 are one float.
            ("i > 0.5", "i", false),
            ("half > 0.7", "half", true),
            ("half >= 0.0", "half", false),
            ("0.7 < half AND half < 3.0", "half", true),
            ("half + 1.0 = 2.0", "half", false),
            ("small = 1.5 OR small > 1.5", "small", true),
            ("price > 0.5", "price", true),
            ("NOT (i IN (1, 2)) AND f IS NOT NULL", "i", true),
            ("i BETWEEN 1 AND 2 AND f + 1.0 = 2.0", "i", true),
            ("f > 0.5", "f", true),
            ("f >= 0.0", "f", false),
            ("d = 0.0", "d", false),
            ("starts_with(s, 's')", "s", true),
            ("array_has(tags, 't1')", "tags", true),
        ] {
            for way in ["ASC", "DESC"] {
                let page =
                    format!("SELECT n FROM sums WHERE {condition} ORDER BY {key} {way}, n LIMIT 9");
                assert_eq!(walked_as_planned(&conn, &page), walked, "{page}");
            }
        }
    }

    /// A condition no row can meet counts none with no statement planned.
    #[test]
    fn a_false_condition_counts_no_row_without_a_plan() {
        let (conn, _dir) = catalog();
        for condition in ["false", "NULL", "1 = 2"] {
            let count = format!("SELECT COUNT(*) AS c FROM t WHERE {condition}");
            assert!(walked_as_planned(&conn, &count), "{count}");
        }
    }

    /// A count that is walked weighs each superfile once in its counters.
    #[test]
    fn a_walked_count_counts_its_pruning_once() {
        let (conn, _dir) = catalog();
        let table = conn.open_table("t").expect("t");
        let files = APPENDS as u64 + 1;
        let sevenths = (col("n") % lit(7_i64)).eq(lit(3_i64));
        for (condition, kept) in [(col("n").lt(lit(100_i64)), 1), (sevenths, files)] {
            // The newest file is opened by the first statement that reads it.
            table.count_where(from_ref(&condition)).expect("count");
            let before = COUNTS_WALKED.get();
            let (_, stats) = with_op_stats(|| table.count_where(from_ref(&condition)));
            assert_eq!(COUNTS_WALKED.get() - before, 1, "{condition}");
            assert_eq!(stats.superfiles_considered, files, "{condition}");
            assert_eq!(stats.presence_pruning_survived, kept, "{condition}");
        }
    }

    /// A lone predicate over a small table is counted by a walk, as the
    /// aggregate two predicates always plan counts it: random conditions over
    /// deleted rows, nulls and a column added after the first superfiles.
    #[test]
    fn a_small_count_is_walked_and_counts_as_the_aggregate() {
        const CONDITIONS: usize = 200;
        const SEED: u64 = 7;
        let (conn, _dir) = catalog();
        let table = conn.open_table("t").expect("t");
        let mut rng = StdRng::seed_from_u64(SEED);
        let leaf = |rng: &mut StdRng| {
            let n = rng.random_range(-10_i64..1300);
            match rng.random_range(0..9) {
                0 => col("n").gt(lit(n)),
                1 => (col("n") % lit(n % 7 + 20)).eq(lit(3_i64)),
                2 => col("s").eq(lit(format!("v{}", n % 13))),
                3 => col("s").is_null(),
                4 => col("ls").like(lit(format!("l{}%", n % 90))),
                5 => col("f").lt(lit(n as f64 / 100.0)),
                6 => col("b"),
                7 => col("late").gt_eq(lit(n)),
                _ => col("n").in_list(vec![lit(n), lit(n + 1), lit(n / 2)], n % 2 == 0),
            }
        };
        let before = COUNTS_WALKED.get();
        for _ in 0..CONDITIONS {
            let mut condition = leaf(&mut rng);
            for _ in 0..rng.random_range(0..4) {
                let other = leaf(&mut rng);
                condition = match rng.random_range(0..3) {
                    0 => condition.and(other),
                    1 => condition.or(other),
                    _ => !condition,
                };
            }
            let walked = table.count_where(from_ref(&condition)).expect("walked");
            let planned = table
                .count_where(&[condition.clone(), col("n").is_null().or(col("b"))])
                .expect("planned");
            assert_eq!(walked[0], planned[0], "{condition}");
        }
        let walked = COUNTS_WALKED.get() - before;
        assert!(
            walked > CONDITIONS as u64 / 2,
            "{walked} counts were walked"
        );
    }

    /// Whether a `WHERE` of `a OR b` (`either`), or of `a AND b`, keeps a row,
    /// where `Err` is a side that fails on it. The other side settles an `OR`
    /// when it is true, and an `AND` when it is false or null.
    fn keeps(
        either: bool,
        a: Result<Option<bool>, ()>,
        b: Result<Option<bool>, ()>,
    ) -> Result<bool, ()> {
        let holds = |side: Result<Option<bool>, ()>| side.map(|value| value == Some(true));
        let (a, b) = (holds(a), holds(b));
        if a == Ok(either) || b == Ok(either) {
            return Ok(either);
        }
        a.and(b)
    }

    /// A condition that fails on one row, beside another that may keep that row
    /// out, is answered right or refused, for a page and for a count. A
    /// statement may refuse one whose other side settles every row, as it
    /// evaluates both by the batch; what it answers, a walk answers.
    #[test]
    fn a_condition_that_fails_on_a_row_is_answered_right_or_refused() {
        const CONDITIONS: usize = 200;
        const SEED: u64 = 11;
        let (conn, _dir) = catalog();
        let table = conn.open_table("t").expect("t");
        let mut rng = StdRng::seed_from_u64(SEED);
        // The last append came after the delete.
        let kept = APPENDS * ROWS_PER_APPEND;
        let live: Vec<i64> = (0..kept + ROWS_PER_APPEND)
            .filter(|n| *n >= kept || n % DELETED_EVERY != 0)
            .collect();
        let (mut pages, mut refused) = (0, 0);
        let before = COUNTS_WALKED.get();
        for _ in 0..CONDITIONS {
            // Divides by zero on the row `at`, when there is a live one.
            let at = rng.random_range(0_i64..1500);
            let than = rng.random_range(0_i64..1300);
            let share = (lit(100_i64) / (col("n") - lit(at))).gt_eq(lit(0_i64));
            let share_of = |n: i64| match n == at {
                true => Err(()),
                false => Ok(Some(100 / (n - at) >= 0)),
            };
            let which = rng.random_range(0..6);
            let other = match which {
                0 => col("s").is_not_null(),
                1 => col("n").gt(lit(than)),
                2 => col("n").lt(lit(than)),
                3 => col("b"),
                4 => (col("n") % lit(50_i64)).eq(lit(than % 50)),
                _ => col("n").not_eq(lit(at)),
            };
            let other_of = |n: i64| {
                Ok(match which {
                    0 => Some(n % NULL_EVERY != 0),
                    1 => Some(n > than),
                    2 => Some(n < than),
                    3 => (n % 3 != 0).then_some(n % 2 == 0),
                    4 => Some(n % 50 == than % 50),
                    _ => Some(n != at),
                })
            };
            let either = rng.random_bool(0.5);
            let (first, second) = match rng.random_bool(0.5) {
                true => (other, share),
                false => (share, other),
            };
            let condition = match either {
                true => first.or(second),
                false => first.and(second),
            };
            let holds = |n: &i64| keeps(either, other_of(*n), share_of(*n));
            let held: Vec<i64> = live
                .iter()
                .copied()
                .filter(|n| holds(n) == Ok(true))
                .collect();
            let settled = live.iter().all(|n| holds(n).is_ok());
            let filter = Unparser::default().expr_to_sql(&condition).expect("sql");

            let limit = [5, 2000][rng.random_range(0..2)];
            let page = format!("SELECT n FROM t WHERE {filter} LIMIT {limit}");
            let walked = pages_walked();
            let got = conn.query_sql(&page);
            pages += pages_walked() - walked;
            if let Ok(got) = &got {
                let ns: Vec<i64> = got
                    .iter()
                    .flat_map(|batch| {
                        batch
                            .column(0)
                            .as_primitive::<Int64Type>()
                            .values()
                            .to_vec()
                    })
                    .collect();
                assert_eq!(ns, held[..held.len().min(limit)], "{page}");
            }
            let planned = statement_only(|| conn.query_sql(&page));
            assert!(got.is_ok() || planned.is_err(), "{page}: {got:?}");

            let counted = table.count_where(from_ref(&condition));
            if let Ok(counted) = &counted {
                assert!(settled, "{filter}: a live row fails it");
                assert_eq!(counted, &[held.len() as u64], "{filter}");
            }
            let planned = conn.query_sql(&format!("SELECT COUNT(*) FROM t WHERE {filter}"));
            assert!(counted.is_ok() || planned.is_err(), "{filter}: {counted:?}");
            refused += usize::from(counted.is_err());
        }
        let counts = COUNTS_WALKED.get() - before;
        assert!(
            pages > 0 && counts > CONDITIONS as u64 / 4 && refused > 0,
            "{pages} pages and {counts} counts were walked, {refused} counts refused"
        );
    }

    /// Rows of each of the three files [`keyed`] appends.
    const KEYED_ROWS: i64 = 3000;
    /// The longest text its `k` holds, in repeats of a digit.
    const LONG_KEY: usize = 3000;

    /// A table `keyed` whose three files hold more rows than a walk reads,
    /// with `keyword` columns: `k`, most values in 30 rows of all three files,
    /// one in no more than a walk reads, one in more, one in a single row and
    /// one long; `half`, in every other row; `tags`, a list with one value
    /// twice; and `late`, which the first file has no column of. Rows are
    /// deleted, some are written again with another key, and `n` ties in
    /// threes under `third`.
    fn keyed() -> (Connection, TempDir) {
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let item = Arc::new(Field::new("item", DataType::LargeUtf8, true));
        let mut fields = vec![
            Field::new("n", DataType::Int64, false),
            Field::new("third", DataType::Int64, true),
            Field::new("k", DataType::LargeUtf8, true),
            Field::new("half", DataType::LargeUtf8, false),
            Field::new("tags", DataType::List(Arc::clone(&item)), true),
            Field::new("f", DataType::Float64, true),
        ];
        let keyword = |name: &str| FtsField::new(name).analyzer("keyword");
        let spec = IndexSpec::new()
            .fts(keyword("k"))
            .fts(keyword("half"))
            .fts(keyword("tags"));
        let table = conn
            .create_table("keyed", Arc::new(Schema::new(fields.clone())), spec)
            .expect("create keyed");
        let key = |n: i64| match n % 100 {
            _ if n == 4500 => Some("only".to_string()),
            _ if n == 4600 => Some("\u{1f}odd".to_string()),
            _ if n % 900 == 17 => Some("7".repeat(LONG_KEY)),
            0..40 => Some(format!("Few{}", n % 4000 / 100 * 100 + n % 40)),
            40..85 => Some("under".to_string()),
            85..90 => None,
            _ => Some(format!("few{}", n % 300)),
        };
        let append = |fields: &[Field], ns: Vec<i64>, key: &dyn Fn(i64) -> Option<String>| {
            let mut tags =
                ListBuilder::new(LargeStringBuilder::new()).with_field(Arc::clone(&item));
            for n in &ns {
                if n % 11 != 0 {
                    tags.append_value([
                        Some("all".into()),
                        Some(format!("t{}", n % 500)),
                        Some("all".into()),
                    ]);
                } else {
                    tags.append(false);
                }
            }
            let mut columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from(ns.clone())),
                Arc::new(Int64Array::from_iter(
                    ns.iter().map(|n| (n % 7 != 0).then_some(n / 3)),
                )),
                Arc::new(LargeStringArray::from_iter(ns.iter().map(|n| key(*n)))),
                Arc::new(LargeStringArray::from_iter_values(
                    ns.iter().map(|n| format!("h{}", n % 2)),
                )),
                Arc::new(tags.finish()),
                Arc::new(Float64Array::from_iter(ns.iter().map(|n| match n % 5 {
                    0 => None,
                    1 => Some(f64::NAN),
                    _ => Some((n % 50) as f64 - 25.0),
                }))),
            ];
            if fields.len() > columns.len() {
                columns.push(Arc::new(LargeStringArray::from_iter_values(
                    ns.iter().map(|n| format!("l{}", n % 400)),
                )));
            }
            let schema = Arc::new(Schema::new(fields.to_vec()));
            let batch = RecordBatch::try_new(schema, columns).expect("batch");
            table.append(&batch, None).expect("append");
        };
        append(&fields, (0..KEYED_ROWS).collect(), &key);
        let late = FieldPatch::named("late")
            .with_type(DataType::LargeUtf8)
            .with_index(ColumnIndex::fts(Analyzer::Keyword));
        conn.apply_schema("keyed", &SchemaPatch::new(vec![late]), None)
            .expect("add late");
        fields.push(Field::new("late", DataType::LargeUtf8, true));
        append(&fields, (KEYED_ROWS..2 * KEYED_ROWS).collect(), &key);
        let gone = (col("n") % lit(13_i64)).eq(lit(4_i64));
        table.delete(gone).expect("delete");
        let mut last: Vec<i64> = (2 * KEYED_ROWS..3 * KEYED_ROWS - 200).collect();
        last.extend((0..200).map(|i| i * 13 + 4));
        append(&fields, last, &|n| match n < KEYED_ROWS {
            true => Some("few99".to_string()),
            false => key(n),
        });
        (conn, dir)
    }

    /// A page of a table past the walk's rows is walked over the rows the term
    /// index finds, and answers as its statement: at every order, at limits
    /// under and over those rows, and with more to check on them.
    #[test]
    fn a_page_of_the_few_rows_an_index_finds_is_the_statements() {
        let (conn, _dir) = keyed();
        // Warm, so the files are open.
        conn.query_sql("SELECT n FROM keyed WHERE half = 'h1' ORDER BY n LIMIT 1")
            .expect("warm");
        let long = "7".repeat(LONG_KEY);
        let walked = [
            "k = 'few99'".to_string(),
            "k = 'only'".to_string(),
            "k = 'none'".to_string(),
            format!("k = '{long}'"),
            "k IN ('few99', 'few98', 'none', 'few99')".to_string(),
            "k = 'few99' OR k = 'few95'".to_string(),
            "k = 'few99' AND half = 'h1'".to_string(),
            "k = 'few99' AND n > 1000 AND n < 7000".to_string(),
            "k IN ('few99', 'few98') AND NOT (half = 'h1')".to_string(),
            "k = 'few99' AND f > 0".to_string(),
            "k = 'few99' AND k <> 'few99'".to_string(),
            "k = 'few99' AND (half = 'h0' OR f IS NULL OR n < 500)".to_string(),
            "k = 'few99' AND third IS NOT NULL".to_string(),
            "late = 'l3'".to_string(),
            "late = 'l3' AND k IS NOT NULL".to_string(),
            "k = 'under'".to_string(),
        ];
        // More rows than a walk reads, or no bound from the index.
        let planned = [
            "half = 'h1'",
            "array_has(tags, 'all')",
            "array_has(tags, 't7')",
            "k = 'few99' OR n = 5",
            "k <> 'few99'",
            "k IS NULL",
            "k LIKE 'few9%'",
            "k = 'FEW99' OR half = 'h0'",
        ];
        let orders = [
            " ORDER BY n",
            " ORDER BY third DESC NULLS LAST, n",
            " ORDER BY third, n DESC",
            " ORDER BY f DESC, n",
            " ORDER BY tags, late DESC, n",
            " ORDER BY half, n, n DESC",
            " ORDER BY k NULLS FIRST, \"n\"",
            " ORDER BY third DESC NULLS LAST, _id ASC NULLS LAST",
        ];
        for order in orders {
            for limit in [0, 1, 10, 5000] {
                let sql = |filter: &str| {
                    format!(
                        "SELECT n, k, \"third\", f, tags, late, _id FROM keyed WHERE {filter}{order} LIMIT {limit}"
                    )
                };
                for filter in &walked {
                    assert!(walked_as_planned(&conn, &sql(filter)), "{}", sql(filter));
                }
                for filter in planned.iter().filter(|_| limit > 0) {
                    assert!(!walked_as_planned(&conn, &sql(filter)), "{}", sql(filter));
                }
            }
        }
        // With no order, any rows the filter keeps fill a page.
        for filter in &walked {
            let page = |limit: usize| {
                let sql = format!("SELECT n, k, _id FROM keyed WHERE {filter} LIMIT {limit}");
                (sql.clone(), conn.query_sql(&sql).expect("page"))
            };
            let (sql, every) = page(5000);
            assert!(walked_as_planned_in(&conn, &sql, false), "{sql}");
            let ns = |rows: &[RecordBatch]| -> Vec<i64> {
                let of =
                    |b: &RecordBatch| b.column(0).as_primitive::<Int64Type>().values().to_vec();
                rows.iter().flat_map(of).collect()
            };
            let every = ns(&every);
            for limit in [0, 1, 10] {
                let (sql, some) = page(limit);
                assert_eq!(ns(&some), every[..limit.min(every.len())], "{sql}");
            }
        }
        walked_as_planned(
            &conn,
            "SELECT n FROM keyed WHERE k = '\u{1f}odd' ORDER BY n LIMIT 5",
        );
        // Forms generated clients send: every name quoted, each column given its own name again.
        for page in [
            r#"SELECT n, "third" AS "third", "_id" AS "_id" FROM "keyed" WHERE "k" = 'few99' ORDER BY "third" DESC NULLS LAST, "_id" ASC NULLS LAST LIMIT 10"#,
            r#"SELECT n, "third" AS "third" FROM "keyed" WHERE "k" IN ('few99', 'few98') ORDER BY "third" ASC NULLS LAST, "_id" ASC NULLS LAST LIMIT 10"#,
            r#"SELECT n, "k" AS "k" FROM "keyed" WHERE ("k" = 'few99' AND ("n" >= 100 AND "n" < 8000)) ORDER BY "third" DESC NULLS LAST, "_id" ASC NULLS LAST LIMIT 10"#,
        ] {
            assert!(walked_as_planned(&conn, page), "{page}");
        }
        // A name the statement gives a column is the one its order means.
        for page in [
            "SELECT n AS \"N\", third AS n, k AS k FROM keyed WHERE k = 'few99' ORDER BY n, \"N\" DESC LIMIT 7",
            "SELECT n AS third, n AS m FROM keyed WHERE k = 'few99' ORDER BY third DESC LIMIT 7",
            "SELECT k AS f, n FROM keyed WHERE f > 0 AND k = 'few99' ORDER BY f, n LIMIT 7",
            "SELECT n AS x FROM keyed WHERE k = 'few99' ORDER BY third NULLS FIRST, n LIMIT 7",
        ] {
            assert!(walked_as_planned(&conn, page), "{page}");
        }
        for page in [
            "SELECT n AS x, third AS x FROM keyed WHERE k = 'few99' LIMIT 7",
            "SELECT n AS x FROM keyed WHERE x = 5 AND k = 'few99' LIMIT 7",
            "SELECT n FROM keyed WHERE k = 'few99' ORDER BY n LIMIT 9223372036854775808",
        ] {
            assert!(!walked_as_planned(&conn, page), "{page}");
        }
        // Orders the walk leaves to the statement.
        for order in [
            "ORDER BY 1",
            "ORDER BY n + 1",
            "ORDER BY none",
            "ORDER BY ALL",
        ] {
            let sql = format!("SELECT n FROM keyed WHERE k = 'few99' {order} LIMIT 3");
            assert!(!walked_as_planned_in(&conn, &sql, false), "{sql}");
        }
    }

    /// A count the postings answer is its statement's, over deleted, rewritten
    /// and null rows, values in several files and the few values a walk checks
    /// with other columns; and a count under a `LIMIT` stops at it.
    #[test]
    fn a_count_of_a_keyword_condition_is_the_statements() {
        let (conn, _dir) = keyed();
        let table = conn.open_table("keyed").expect("keyed");
        // Warm, so the files are open.
        conn.query_sql("SELECT n FROM keyed WHERE half = 'h1' ORDER BY n LIMIT 1")
            .expect("warm");
        let long = "7".repeat(LONG_KEY);
        let few_and_columns = [
            "k = 'few99' AND f > 0",
            "k IN ('few99', 'few98') AND NOT (half = 'h1')",
            "late = 'l3' AND third IS NOT NULL AND n % 2 = 1",
            "k = 'few99' OR k = 'few95' OR late = 'l3'",
            "k = 'few99' AND half = 'h1'",
        ];
        let from_postings = [
            "half = 'h1'".to_string(),
            "half IN ('h0', 'h1', 'h1')".to_string(),
            "k = 'only'".to_string(),
            "k = 'none'".to_string(),
            "k = 'FEW99'".to_string(),
            "k = 'under'".to_string(),
            format!("k = '{long}'"),
            "k IN ('few99', 'few98', 'none', 'few99')".to_string(),
            "k = 'few99' AND k = 'few98'".to_string(),
            "late = 'l3'".to_string(),
        ];
        let walks = |filter: &str| {
            let before = COUNTS_WALKED.get();
            for sql in [
                format!("SELECT COUNT(*) FROM keyed WHERE {filter}"),
                format!("SELECT count(*) AS \"C\" FROM keyed WHERE {filter}"),
            ] {
                assert!(walked_as_planned(&conn, &sql), "{sql}");
            }
            let walked = COUNTS_WALKED.get() - before;
            // Short of the postings' answer, a limit may be reached by a walk.
            for limit in [0, 1, 20, 1_000_000] {
                let sql = format!(
                    "SELECT COUNT(*) AS c FROM (SELECT 1 AS one FROM keyed WHERE {filter} LIMIT {limit}) few"
                );
                assert!(walked_as_planned(&conn, &sql), "{sql}");
            }
            walked
        };
        for filter in &from_postings {
            assert_eq!(walks(filter), 0, "{filter}");
        }
        for filter in few_and_columns {
            assert!(walks(filter) > 0, "{filter}");
        }
        // Two conditions are counted from their postings.
        let sql = "SELECT COUNT(*) AS c FROM (SELECT 1 AS one FROM keyed \
                   WHERE k = 'few99' AND k = 'few98' LIMIT 20) few";
        assert!(walked_as_planned(&conn, sql), "{sql}");
        // The same condition through `count_where`.
        for (condition, sql) in [
            (col("half").eq(lit("h1")), "half = 'h1'"),
            (
                col("k").in_list(vec![lit("few99"), lit("few98")], false),
                "k IN ('few99', 'few98')",
            ),
            (
                col("k").eq(lit("few99")).and(col("f").gt(lit(0.0))),
                "k = 'few99' AND f > 0",
            ),
        ] {
            let rows = conn
                .query_sql(&format!("SELECT n FROM keyed WHERE {sql}"))
                .expect("rows");
            let rows: usize = rows.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(
                table.count_where(&[condition]).expect("count"),
                [rows as u64],
                "{sql}"
            );
        }
        // Counts read as totals and groups are.
        for sql in [
            "SELECT COUNT(k) FROM keyed WHERE k = 'few99'",
            "SELECT COUNT(DISTINCT k) FROM keyed WHERE k = 'few99'",
            "SELECT COUNT(*) FILTER (WHERE n > 5) FROM keyed WHERE k = 'few99'",
            "SELECT COUNT(*) FROM keyed WHERE k = 'few99' GROUP BY half",
        ] {
            assert!(walked_as_planned_in(&conn, sql, false), "{sql}");
        }
        // Counts left to the statement.
        for sql in [
            "SELECT COUNT(*) FROM keyed WHERE f > 0",
            "SELECT COUNT(*) FROM keyed WHERE k = 'few99' OR n = 5",
            "SELECT COUNT(*) OVER () FROM keyed WHERE k = 'few99'",
            "SELECT COUNT(*) FROM keyed WHERE k = 'few99' LIMIT 0",
            "SELECT COUNT(*) FROM keyed WHERE k = 'few99' HAVING COUNT(*) > 1000",
            "SELECT COUNT(*) FROM (SELECT n FROM keyed WHERE k = 'few99' LIMIT 5) x WHERE n > 100",
            "SELECT COUNT(*) FROM (SELECT DISTINCT 1 FROM keyed WHERE k = 'few99' LIMIT 5) x",
            "SELECT COUNT(*) FROM (SELECT 1 FROM keyed WHERE k = 'few99' LIMIT 5 OFFSET 30) x",
            "SELECT COUNT(*) FROM keyed WHERE none = 'few99'",
            "SELECT COUNT(*) FROM (SELECT N'x' FROM keyed WHERE k = 'few99' LIMIT 5) x",
            "SELECT COUNT(*) FROM (SELECT X'zz' FROM keyed WHERE k = 'few99' LIMIT 5) x",
            "SELECT COUNT(*) FROM (SELECT 1 FROM keyed WHERE k = 'few99' LIMIT 9223372036854775808) x",
        ] {
            assert!(!walked_as_planned_in(&conn, sql, false), "{sql}");
        }
    }

    /// A count of a keyword value in a table with no deleted rows opens no file
    /// and is its statement's, as is one of a table with no rows.
    #[test]
    fn a_count_of_a_keyword_value_opens_no_file() {
        let dir = TempDir::new().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path");
        let schema = Arc::new(Schema::new(vec![Field::new(
            "k",
            DataType::LargeUtf8,
            true,
        )]));
        let conn = connect(uri).expect("connect");
        let table = conn
            .create_table(
                "t",
                Arc::clone(&schema),
                IndexSpec::new().fts(FtsField::new("k").analyzer("keyword")),
            )
            .expect("create");
        let sql = "SELECT COUNT(*) FROM t WHERE k IN ('v1', 'v2', 'v1', 'v9')";
        assert!(walked_as_planned(&conn, sql));
        for file in 0..3 {
            let keys: ArrayRef = Arc::new(LargeStringArray::from_iter(
                (0..1000_i64).map(|n| (n % 5 != 0).then(|| format!("v{}", (n + file) % 4))),
            ));
            table
                .append(
                    &RecordBatch::try_new(Arc::clone(&schema), vec![keys]).expect("batch"),
                    None,
                )
                .expect("append");
        }
        let cold = connect(uri).expect("connect");
        let rows = cold.query_sql(sql).expect("count");
        assert_eq!(rows[0].column(0).as_primitive::<Int64Type>().value(0), 1200);
        // Only a table whose files are open is walked.
        let read = cold.open_table("t").expect("t");
        let before = COUNTS_WALKED.get();
        let counted = read
            .count_where(&[col("k").like(lit("v%"))])
            .expect("count");
        assert_eq!((counted, COUNTS_WALKED.get() - before), (vec![2400], 0));
        assert!(walked_as_planned(&cold, sql));
    }

    /// Conditions that one row can meet twice, or that span columns, count each
    /// row once in a table with no deleted rows.
    #[test]
    fn a_count_adds_up_only_values_no_row_shares() {
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let item = Arc::new(Field::new("item", DataType::LargeUtf8, true));
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::LargeUtf8, true),
            Field::new("tags", DataType::List(Arc::clone(&item)), true),
            Field::new("b1", DataType::Boolean, true),
            Field::new("b2", DataType::Boolean, true),
        ]));
        let keyword = |name: &str| FtsField::new(name).analyzer("keyword");
        let spec = IndexSpec::new().fts(keyword("k")).fts(keyword("tags"));
        let table = conn
            .create_table("t", Arc::clone(&schema), spec)
            .expect("create");
        for _ in 0..2 {
            let mut tags =
                ListBuilder::new(LargeStringBuilder::new()).with_field(Arc::clone(&item));
            for n in 0..900 {
                tags.append_value([Some("all".to_string()), Some(format!("t{}", n % 9))]);
            }
            let columns: Vec<ArrayRef> = vec![
                Arc::new(LargeStringArray::from_iter(
                    (0..900).map(|n| (n % 7 != 0).then(|| format!("v{}", n % 3))),
                )),
                Arc::new(tags.finish()),
                Arc::new(BooleanArray::from_iter((0..900).map(|n| Some(n % 2 == 0)))),
                Arc::new(BooleanArray::from_iter((0..900).map(|n| Some(n % 3 == 0)))),
            ];
            let rows = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
            table.append(&rows, None).expect("append");
        }
        for condition in [
            "array_has(tags, 'all') OR array_has(tags, 't7')",
            "array_has(tags, 't7') OR array_has(tags, 't7')",
            "k = 'v1' OR array_has(tags, 't7')",
            "k = 'v1' OR k = 'v2' OR k = 'v1'",
            "k IN ('v1', NULL)",
            "NOT (k = 'v1')",
            "b1 OR b2",
            "b1 = true OR b2 = true",
        ] {
            let count = format!("SELECT COUNT(*) FROM t WHERE {condition}");
            let counted = walked_as_planned(&conn, &count);
            assert!(counted || condition != "k = 'v1' OR k = 'v2' OR k = 'v1'");
        }
    }

    /// A count walks no more files than it is quick to prune.
    #[test]
    fn a_count_of_many_files_is_planned() {
        const FILES: i64 = 64;
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema: SchemaRef =
            Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, false)]));
        let table = conn
            .create_table("t", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let append = |n: i64| {
            let ns: ArrayRef = Arc::new(Int64Array::from(vec![n]));
            let batch = RecordBatch::try_new(Arc::clone(&schema), vec![ns]).expect("batch");
            table.append(&batch, None).expect("append");
        };
        let walks = |rows: i64| {
            let any = (col("n") % lit(2_i64)).gt_eq(lit(0_i64));
            let before = COUNTS_WALKED.get();
            for _ in 0..2 {
                let counted = table.count_where(from_ref(&any)).expect("count");
                assert_eq!(counted, [rows as u64]);
            }
            COUNTS_WALKED.get() - before
        };
        (0..FILES).for_each(append);
        assert!(walks(FILES) > 0);
        append(FILES);
        assert_eq!(walks(FILES + 1), 0);
    }

    /// A count over a column of long text is planned, however few its rows and
    /// however small the file stores them: under a name given later too, and
    /// where one repeated text is stored once.
    #[test]
    fn a_count_over_long_text_is_planned() {
        const ROWS: usize = 40;
        const TEXT_BYTES: usize = 8 * 1024;
        let conn = connect("memory://").expect("connect");
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("text", DataType::LargeUtf8, false),
            Field::new("same", DataType::LargeUtf8, false),
        ]));
        let table = conn
            .create_table("t", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        let mut rng = StdRng::seed_from_u64(1);
        let mut text = || -> String {
            (0..TEXT_BYTES)
                .map(|_| char::from(rng.random_range(b'a'..=b'z')))
                .collect()
        };
        let same = text();
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from_iter_values(0..ROWS as i64)),
            Arc::new(LargeStringArray::from_iter_values(
                (0..ROWS).map(|_| text()),
            )),
            Arc::new(LargeStringArray::from_iter_values((0..ROWS).map(|_| &same))),
        ];
        table
            .append(&RecordBatch::try_new(schema, columns).expect("batch"), None)
            .expect("append");
        let walks = |condition: Expr| {
            let before = COUNTS_WALKED.get();
            let table = conn.open_table("t").expect("t");
            let counted = table.count_where(from_ref(&condition)).expect("count");
            assert_eq!(counted, [ROWS as u64], "{condition}");
            COUNTS_WALKED.get() - before
        };
        let has_an_a = |column: &str| col(column).like(lit("%a%"));
        assert_eq!(walks((col("n") % lit(2_i64)).gt_eq(lit(0_i64))), 1);
        assert_eq!(walks(has_an_a("text")), 0);
        assert_eq!(walks(has_an_a("same")), 0);
        let fields = conn.schema("t").expect("schema");
        let field = fields.fields().iter().find(|field| field.name == "text");
        let rename = FieldPatch::named("words")
            .with_type(DataType::LargeUtf8)
            .with_id(field.expect("text").id);
        conn.apply_schema("t", &SchemaPatch::new(vec![rename]), None)
            .expect("rename");
        assert_eq!(walks(has_an_a("words")), 0);
    }

    /// A count walks only files this process has open: a new connection's
    /// first one is planned, and may be answered from statistics alone.
    #[test]
    fn a_count_walks_only_files_already_open() {
        let (_conn, dir) = catalog();
        let cold = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let table = cold.open_table("t").expect("t");
        let condition = (col("n") % lit(2_i64)).eq(lit(1_i64));
        let before = COUNTS_WALKED.get();
        let first = table.count_where(from_ref(&condition)).expect("first");
        assert_eq!(COUNTS_WALKED.get() - before, 0, "nothing is open yet");
        let again = table.count_where(from_ref(&condition)).expect("again");
        assert_eq!(COUNTS_WALKED.get() - before, 1, "the first count's files");
        assert_eq!(first, again);
    }

    /// A condition that is no truth value of a row is refused, with every row
    /// deleted too.
    #[test]
    fn a_count_of_a_number_or_an_aggregate_is_refused() {
        let (conn, _dir) = catalog();
        let table = conn.open_table("t").expect("t");
        let refused = || {
            for condition in [col("n"), sum(col("n")).gt(lit(3_i64))] {
                let counted = table.count_where(from_ref(&condition));
                assert!(counted.is_err(), "{condition}: {counted:?}");
            }
        };
        refused();
        table.delete(col("n").is_not_null()).expect("delete");
        refused();
    }

    /// A count that asks the time is planned, not walked first: only a
    /// statement has a time it started.
    #[test]
    fn a_count_that_asks_the_time_is_planned() {
        let (conn, _dir) = catalog();
        let table = conn.open_table("t").expect("t");
        let odd = (col("n") % lit(2_i64)).eq(lit(1_i64));
        let counted = table.count_where(from_ref(&odd)).expect("count");
        let handle = conn.open_table_handle("t").expect("open t");
        let superfile = handle.pinned_reader().manifest().superfiles[0].superfile_id;
        walk_probe::watch(superfile);
        let past = now().gt(lit(ScalarValue::TimestampNanosecond(Some(0), None)));
        let asked = table.count_where(&[odd.clone().and(past)]).expect("count");
        assert_eq!(asked, counted);
        assert_eq!(walk_probe::windows(superfile), (0, 0), "no row was walked");
        table.count_where(&[odd]).expect("count");
        assert_eq!(walk_probe::windows(superfile).0, 1, "one without it is");
    }

    /// Ids a subquery picks by the values of a list column are counted the
    /// same alone, where the count is no walk, and beside other conditions.
    #[test]
    fn a_count_of_ids_a_list_picks_is_the_same_alone_and_beside_others() {
        const ROWS: i64 = 60;
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let item = Arc::new(Field::new("item", DataType::Int64, true));
        let schema: SchemaRef = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("ports", DataType::List(item), true),
        ]));
        let table = conn
            .create_table("t", Arc::clone(&schema), IndexSpec::new())
            .expect("create");
        // Row n holds n and n + 100, but every seventh holds no list and every fifth a null.
        let ports = |n: i64| (n % 7 != 0).then(|| vec![(n % 5 != 0).then_some(n), Some(n + 100)]);
        for file in 0..2 {
            let ns = file * ROWS / 2..(file + 1) * ROWS / 2;
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from_iter_values(ns.clone())),
                Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
                    ns.map(ports),
                )),
            ];
            let batch = RecordBatch::try_new(Arc::clone(&schema), columns).expect("batch");
            table.append(&batch, None).expect("append");
        }
        table
            .delete((col("n") % lit(11_i64)).eq(lit(1_i64)))
            .expect("delete");
        let provider = Arc::new(
            table
                .local_handle()
                .reader()
                .expect("reader")
                .sql_provider(),
        );
        let picked = |low: i64, high: i64| {
            let ids = LogicalPlanBuilder::scan("t", provider_as_source(provider.clone()), None)
                .and_then(|plan| plan.project(vec![col("_id"), col("ports")]))
                .and_then(|plan| plan.unnest_column("ports"))
                .and_then(|plan| plan.filter(col("ports").between(lit(low), lit(high))))
                .and_then(|plan| plan.project(vec![col("_id")]))
                .and_then(|plan| plan.build())
                .expect("plan");
            in_subquery(col("_id"), Arc::new(ids))
        };
        let holds = |low: i64, high: i64| {
            let live = (0..ROWS).filter(|n| n % 11 != 1);
            live.filter(|&n| {
                ports(n).is_some_and(|ports| {
                    ports
                        .into_iter()
                        .flatten()
                        .any(|port| (low..=high).contains(&port))
                })
            })
            .count() as u64
        };
        let small = (col("n") % lit(2_i64)).eq(lit(0_i64));
        let even = (0..ROWS).filter(|n| n % 11 != 1 && n % 2 == 0).count() as u64;
        let ranges = [(0, 20), (15, 115), (100, 130), (500, 600)];
        for (low, high) in ranges {
            let alone = table.count_where(&[picked(low, high)]).expect("alone");
            assert_eq!(alone, [holds(low, high)], "{low} to {high}");
        }
        let mut asked: Vec<Expr> = ranges.map(|(low, high)| picked(low, high)).to_vec();
        asked.push(small);
        let mut expected = ranges.map(|(low, high)| holds(low, high)).to_vec();
        expected.push(even);
        assert_eq!(table.count_where(&asked).expect("together"), expected);
    }

    /// A count of more rows than a walk reads is planned, and so is one of a
    /// column the table lacks, which its statement reports.
    #[test]
    fn a_count_of_a_superfile_past_the_walk_is_planned() {
        let (conn, _dir) = catalog();
        let big = conn.open_table("big").expect("big");
        let before = COUNTS_WALKED.get();
        let odd = (col("n") % lit(2_i64)).eq(lit(1_i64));
        assert_eq!(
            big.count_where(&[odd]).expect("count"),
            [BIG_ROWS as u64 / 2]
        );
        assert_eq!(COUNTS_WALKED.get(), before, "planned");
        let missing = col("absent").gt(lit(1_i64));
        assert!(big.count_where(&[missing]).is_err(), "a column it lacks");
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

    /// A page planned while its files were not open is walked when it is asked
    /// for again. One no walk answers is tried on the 1st, 2nd, 4th... repeat.
    #[test]
    fn a_page_planned_once_is_walked_when_it_can_be() {
        let (conn, _dir) = catalog();
        let page = "SELECT n FROM t ORDER BY n LIMIT 5";
        let walked = || {
            let before = pages_walked();
            conn.query_sql(page).expect("page");
            pages_walked() > before
        };
        assert!(!walked(), "no file is open");
        conn.query_sql("SELECT n FROM t").expect("open every file");
        assert_eq!([walked(), walked(), walked(), walked()], [true; 4]);

        let page = "SELECT n FROM big WHERE n > 4900 ORDER BY n LIMIT 5";
        for _ in 0..=4 {
            conn.query_sql(page).expect("planned");
        }
        // Asked for four times since it was first planned, and planned again on three.
        let plans = &conn.inner.statement_plans;
        let held_back = [5, 6, 7, 8].map(|_| plans.get(page).is_none());
        assert_eq!(held_back, [false, false, false, true]);
    }

    /// An ordered page is the statement's until its files are open.
    #[test]
    fn an_ordered_page_is_walked_over_open_files() {
        let (conn, _dir) = catalog();
        let page = "SELECT n FROM t ORDER BY n LIMIT";
        assert!(!walked_as_planned(&conn, &format!("{page} 5")), "cold");
        conn.query_sql("SELECT n FROM t").expect("open every file");
        assert!(walked_as_planned(&conn, &format!("{page} 6")), "open");
    }

    /// Long text to check on the rows an index finds is a statement's to
    /// stream, however few the rows; the same rows are walked without it.
    #[test]
    fn long_text_of_indexed_rows_is_not_held_at_once() {
        /// More rows than a walk reads with no index.
        const ROWS: usize = 4200;
        /// Decodes to more than a walk holds, over the rows of one value of `k`.
        const TEXT_BYTES: usize = 2 * 1024;
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("k", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let keys = IndexSpec::new().fts(FtsField::new("k").analyzer("keyword"));
        let table = conn
            .create_table("long", Arc::clone(&schema), keys)
            .expect("create");
        let text = "z".repeat(TEXT_BYTES);
        let rows = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from_iter_values(0..ROWS as i64)) as ArrayRef,
                Arc::new(LargeStringArray::from_iter_values(
                    (0..ROWS).map(|n| if n < 200 { "few" } else { "most" }),
                )),
                Arc::new(LargeStringArray::from_iter_values(
                    (0..ROWS).map(|_| text.as_str()),
                )),
            ],
        )
        .expect("rows");
        table.append(&rows, None).expect("append");
        let page = "SELECT n FROM long WHERE k = 'most' AND n > 7 ORDER BY n LIMIT 5";
        // Warm, so the files are open.
        conn.query_sql("SELECT n FROM long ORDER BY n LIMIT 1")
            .expect("warm");
        assert!(walked_as_planned(&conn, page), "numbers");
        let page = "SELECT n FROM long WHERE k = 'most' AND body LIKE '%z' ORDER BY n LIMIT 5";
        assert!(!walked_as_planned(&conn, page), "long text");
        // No more rows are held than the files have, whatever an index counts.
        let handle = conn.open_table_handle("long").expect("open");
        let reader = handle.pinned_reader();
        let files = &reader.manifest().superfiles;
        assert!(reader.row_groups(u64::MAX, files, &[], &["n"]).is_some());
        assert!(reader.row_groups(u64::MAX, files, &[], &["body"]).is_none());
    }

    /// Rows an index finds may be the longest of the table: those are left to the
    /// statement to stream once enough of them are read, checked or sorted by.
    /// Short ones among as many are walked.
    #[test]
    fn long_text_of_the_indexed_rows_alone_is_not_held_at_once() {
        const ROWS: usize = 40_000;
        const NAMED: usize = 300;
        const TEXT_BYTES: usize = 20 * 1024;
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("k", DataType::LargeUtf8, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let keys = IndexSpec::new().fts(FtsField::new("k").analyzer("keyword"));
        let table = conn
            .create_table("skewed", Arc::clone(&schema), keys)
            .expect("create");
        let text = "z".repeat(TEXT_BYTES);
        let row = |n: usize| match n {
            n if n < NAMED => ("long", text.as_str()),
            n if n < 2 * NAMED => ("short", "yz"),
            _ => ("other", ""),
        };
        let rows = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from_iter_values(0..ROWS as i64)) as ArrayRef,
                Arc::new(LargeStringArray::from_iter_values(
                    (0..ROWS).map(|n| row(n).0),
                )),
                Arc::new(LargeStringArray::from_iter_values(
                    (0..ROWS).map(|n| row(n).1),
                )),
            ],
        )
        .expect("rows");
        table.append(&rows, None).expect("append");
        conn.query_sql("SELECT n FROM skewed ORDER BY n LIMIT 1")
            .expect("open");
        for (named, walked) in [("long", false), ("short", true)] {
            for rest in [
                "AND body LIKE '%z' ORDER BY n LIMIT 5",
                "ORDER BY body, n DESC LIMIT 5",
            ] {
                let page = format!("SELECT n FROM skewed WHERE k = '{named}' {rest}");
                assert_eq!(walked_as_planned(&conn, &page), walked, "{page}");
            }
        }
        // The first group fills this page.
        let page = "SELECT n FROM skewed WHERE k = 'long' AND body LIKE '%z' LIMIT 1";
        assert!(walked_as_planned(&conn, page));
    }

    /// A small table's long text is not sorted, or checked for a sorted page, by
    /// a walk: each caller would hold all of it. The same rows are walked by
    /// their numbers.
    #[test]
    fn long_text_of_a_small_table_is_not_sorted_at_once() {
        const ROWS: usize = 1000;
        const TEXT_BYTES: usize = 8 * 1024;
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("body", DataType::LargeUtf8, false),
        ]));
        let rows = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..ROWS as i64)) as ArrayRef,
                Arc::new(LargeStringArray::from_iter_values(
                    (0..ROWS).map(|n| format!("{:0>TEXT_BYTES$}", n * 7919 % ROWS)),
                )),
            ],
        )
        .expect("rows");
        conn.create_table("texts", schema, IndexSpec::new())
            .expect("create")
            .append(&rows, None)
            .expect("append");
        conn.query_sql("SELECT n FROM texts LIMIT 1").expect("open");
        for (page, walked) in [
            ("SELECT n FROM texts ORDER BY n DESC LIMIT 5", true),
            ("SELECT body FROM texts ORDER BY n DESC LIMIT 5", true),
            ("SELECT n FROM texts ORDER BY body LIMIT 5", false),
            (
                "SELECT n FROM texts WHERE body LIKE '%9' ORDER BY n LIMIT 5",
                false,
            ),
            // With no order, a page the first rows fill is walked.
            ("SELECT n FROM texts WHERE body LIKE '0%' LIMIT 5", true),
            ("SELECT n FROM texts WHERE body LIKE '%none' LIMIT 5", false),
        ] {
            assert_eq!(walked_as_planned(&conn, page), walked, "{page}");
        }
    }

    /// Every other shape is planned: an offset, an aggregate,
    /// `DISTINCT`, a function in the projection, a join, a
    /// subquery, a CTE, a union, `text_match`, a volatile function, and a
    /// filtered page over more rows than the walk reads.
    #[test]
    fn other_shapes_are_planned() {
        let (conn, _dir) = catalog();
        for sql in [
            "SELECT n FROM t LIMIT 5 OFFSET 2",
            "SELECT n FROM t LIMIT 5 OFFSET 0",
            "SELECT n FROM t",
            "SELECT count(*) FROM t LIMIT 1",
            "SELECT DISTINCT b FROM t LIMIT 10",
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

    /// An ordered page of the many rows a keyword finds is the statement's in both
    /// directions, wherever the nulls go and with equal values parted by `_id`,
    /// after a delete of its first rows and after its files merge.
    #[test]
    fn an_ordered_page_of_many_found_rows_is_the_statements() {
        const ROWS: i64 = 40_000;
        const NAMED_EVERY: i64 = 12;
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("at", DataType::Int64, false),
            Field::new("maybe", DataType::Int64, true),
            Field::new("tens", DataType::Int64, false),
            Field::new("n", DataType::Int64, false),
            Field::new("k", DataType::LargeUtf8, false),
        ]));
        let indexes = IndexSpec::new()
            .fts(FtsField::new("k").analyzer("keyword"))
            .range("at")
            .range("maybe")
            .range("tens");
        let table = conn
            .create_table("events", Arc::clone(&schema), indexes)
            .expect("create");
        for ids in [0..ROWS / 2, ROWS / 2..ROWS] {
            let at = |n: i64| n * 7919 % ROWS;
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from_iter_values(ids.clone().map(at))),
                Arc::new(Int64Array::from_iter(
                    ids.clone().map(|n| (n % 5 != 0).then(|| at(n))),
                )),
                Arc::new(Int64Array::from_iter_values(
                    ids.clone().map(|n| n / 7 % 10),
                )),
                Arc::new(Int64Array::from_iter_values(ids.clone())),
                Arc::new(LargeStringArray::from_iter_values(
                    ids.map(|n| if n % NAMED_EVERY == 0 { "x" } else { "y" }),
                )),
            ];
            let rows = RecordBatch::try_new(Arc::clone(&schema), columns).expect("rows");
            table.append(&rows, None).expect("append");
        }
        let check = |stage: &str| {
            conn.query_sql("SELECT n FROM events ORDER BY n LIMIT 1")
                .expect("open");
            for order in [
                "at",
                "at DESC, _id",
                "maybe NULLS LAST, n",
                "maybe DESC NULLS LAST",
                "maybe NULLS FIRST, n",
                "tens, _id",
                "tens DESC, _id",
                "tens, _id DESC",
                "n",
            ] {
                for filter in ["", "AND n > 100", "AND maybe IS NOT NULL"] {
                    let page = format!(
                        "SELECT n, at FROM events WHERE k = 'x' {filter} ORDER BY {order} LIMIT 9"
                    );
                    assert!(walked_as_planned(&conn, &page), "{stage}: {page}");
                }
            }
        };
        check("new");
        let first_and_last = col("at").lt(lit(400_i64)).or(col("at").gt(lit(ROWS - 400)));
        table.delete(first_and_last).expect("delete");
        check("deleted");
        table
            .optimize(&OptimizeOptions::default())
            .expect("optimize");
        check("merged");
    }

    /// A page by a range-indexed column whose type was widened is the statement's
    /// over files of both types.
    #[test]
    fn an_ordered_page_over_a_widened_column_is_the_statements() {
        const ROWS: i32 = 6_000;
        const NAMED_EVERY: i32 = 10;
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let of_type = |at: DataType| {
            Arc::new(Schema::new(vec![
                Field::new("at", at, false),
                Field::new("k", DataType::LargeUtf8, false),
            ]))
        };
        let indexes = IndexSpec::new()
            .fts(FtsField::new("k").analyzer("keyword"))
            .range("at");
        let table = conn
            .create_table("t", of_type(DataType::Int32), indexes)
            .expect("create");
        let append = |at: ArrayRef| {
            let keys = (0..ROWS).map(|n| if n % NAMED_EVERY == 0 { "x" } else { "y" });
            let keys: ArrayRef = Arc::new(LargeStringArray::from_iter_values(keys));
            let schema = of_type(at.data_type().clone());
            let rows = RecordBatch::try_new(schema, vec![at, keys]).expect("rows");
            table.append(&rows, None).expect("append");
        };
        append(Arc::new(Int32Array::from_iter_values(
            (0..ROWS).map(|n| n * 7 - ROWS),
        )));
        let widen = FieldPatch::named("at").with_type(DataType::Int64);
        conn.apply_schema("t", &SchemaPatch::new(vec![widen]), None)
            .expect("widen");
        let wide = |n: i32| i64::from(n) * 7 - 3 + (i64::from(n % 20) << 33);
        append(Arc::new(Int64Array::from_iter_values((0..ROWS).map(wide))));
        conn.query_sql("SELECT at FROM t ORDER BY k LIMIT 1")
            .expect("open");
        for order in ["at", "at DESC", "at, _id", "at DESC, _id"] {
            for filter in ["", "AND at > 5", "AND at < 9000000000"] {
                let page =
                    format!("SELECT at FROM t WHERE k = 'x' {filter} ORDER BY {order} LIMIT 9");
                assert!(walked_as_planned(&conn, &page), "{page}");
            }
        }
    }

    /// An index's rows are sorted for a page up to [`MAX_SORTED_ROWS`] of them, and
    /// past it the page is the statement's, though a walk may read more.
    #[test]
    fn an_ordered_page_sorts_no_more_found_rows_than_the_limit() {
        const PAST_LIMIT_EVERY: i64 = 16;
        const AT_LIMIT_EVERY: i64 = 17;
        const ROWS: i64 = MAX_SORTED_ROWS as i64 * AT_LIMIT_EVERY;
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let every = |step: i64| {
            let keys = (0..ROWS).map(move |n| if n % step == 0 { "x" } else { "y" });
            Arc::new(LargeStringArray::from_iter_values(keys)) as ArrayRef
        };
        let ns: ArrayRef = Arc::new(Int64Array::from_iter_values((0..ROWS).rev()));
        let rows = RecordBatch::try_from_iter([
            ("n", ns),
            ("past", every(PAST_LIMIT_EVERY)),
            ("at", every(AT_LIMIT_EVERY)),
        ])
        .expect("rows");
        let keyword = |column: &str| FtsField::new(column).analyzer("keyword");
        let indexes = IndexSpec::new().fts(keyword("past")).fts(keyword("at"));
        conn.create_table("t", rows.schema(), indexes)
            .expect("create")
            .append(&rows, None)
            .expect("append");
        conn.query_sql("SELECT n FROM t ORDER BY n LIMIT 1")
            .expect("open");
        for (column, walked) in [("at", true), ("past", false)] {
            let page = format!("SELECT n FROM t WHERE {column} = 'x' ORDER BY n LIMIT 9");
            assert_eq!(walked_as_planned(&conn, &page), walked, "{page}");
        }
        let unordered = "SELECT n FROM t WHERE past = 'x' LIMIT 9";
        assert!(walked_as_planned(&conn, unordered), "{unordered}");
    }

    /// An ordered page of a table of many files and rows is left to its statement
    /// before the files are pruned.
    #[test]
    fn an_ordered_page_of_many_files_is_not_pruned_twice() {
        const FILES: i64 = 70;
        const ROWS: i64 = 100;
        let dir = TempDir::new().expect("tempdir");
        let conn = connect(dir.path().to_str().expect("utf8 path")).expect("connect");
        let ns: ArrayRef = Arc::new(Int64Array::from_iter_values(0..ROWS));
        let rows = RecordBatch::try_from_iter([("n", ns)]).expect("rows");
        let table = conn
            .create_table("t", rows.schema(), IndexSpec::new())
            .expect("create");
        for _ in 0..FILES {
            table.append(&rows, None).expect("append");
        }
        conn.query_sql("SELECT COUNT(n) FROM t").expect("open");
        let page = "SELECT n FROM t WHERE n > 7 ORDER BY n LIMIT 5";
        let handle = conn.open_table_handle("t").expect("open");
        let superfile = handle.pinned_reader().manifest().superfiles[0].superfile_id;
        walk_probe::watch(superfile);
        assert!(!walked_as_planned(&conn, page), "{page}");
        assert_eq!(walk_probe::pages_pruned(superfile), 0, "declined first");
        conn.query_sql("SELECT n FROM t WHERE n > 7 LIMIT 5")
            .expect("page");
        assert_eq!(walk_probe::pages_pruned(superfile), 1, "pruned to read");
    }

    /// An ordered page read while rows are deleted and files merge holds whole
    /// deletes, in order, and never a row more than the page before it.
    #[test]
    fn an_ordered_page_read_while_rows_go_and_files_merge_is_one_snapshot() {
        const ROWS: i64 = 6_000;
        const NAMED: i64 = 240;
        const DELETES: i64 = 40;
        const EACH: i64 = 5;
        let dir = TempDir::new().expect("tempdir");
        let strong = ConnectOptions::new().with_read_consistency(Consistency::Strong);
        let conn = connect_with(dir.path().to_str().expect("utf8 path"), strong).expect("connect");
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new("k", DataType::LargeUtf8, false),
        ]));
        let keys = IndexSpec::new().fts(FtsField::new("k").analyzer("keyword"));
        let table = conn
            .create_table("t", Arc::clone(&schema), keys)
            .expect("create");
        for ids in [0..ROWS / 2, ROWS / 2..ROWS] {
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from_iter_values(ids.clone())),
                Arc::new(LargeStringArray::from_iter_values(
                    ids.map(|n| if n % (ROWS / NAMED) == 0 { "x" } else { "y" }),
                )),
            ];
            let rows = RecordBatch::try_new(Arc::clone(&schema), columns).expect("rows");
            table.append(&rows, None).expect("append");
        }
        let (mut asked, mut seen, mut walked) = (0_i64, NAMED as usize, 0);
        let mut page = || {
            asked += 1;
            let sql = format!(
                "SELECT n FROM t WHERE k = 'x' AND n > {} ORDER BY n LIMIT 1000",
                -asked
            );
            let before = pages_walked();
            let read = conn.query_sql(&sql).expect("page");
            walked += pages_walked() - before;
            let of = |batch: &RecordBatch| {
                batch
                    .column(0)
                    .as_primitive::<Int64Type>()
                    .values()
                    .to_vec()
            };
            let ns: Vec<i64> = read.iter().flat_map(of).collect();
            assert!(ns.is_sorted(), "{sql}");
            assert_eq!(ns.len() as i64 % EACH, 0, "{sql}: whole deletes");
            assert!(ns.len() <= seen, "{sql}: {} rows after {seen}", ns.len());
            seen = ns.len();
        };
        thread::scope(|scope| {
            let writer = scope.spawn(|| {
                for delete in 0..DELETES {
                    let from = delete * EACH * (ROWS / NAMED);
                    let to = from + EACH * (ROWS / NAMED);
                    let gone = col("n").gt_eq(lit(from)).and(col("n").lt(lit(to)));
                    table.delete(gone).expect("delete");
                    if delete % 10 == 9 {
                        table
                            .optimize(&OptimizeOptions::default())
                            .expect("optimize");
                    }
                }
            });
            while !writer.is_finished() {
                page();
            }
        });
        page();
        page();
        assert_eq!(seen as i64, NAMED - DELETES * EACH);
        assert!(walked > 0, "some pages were walked");
    }

    /// A page the connection's budget has no room to sort is its statement's.
    #[test]
    fn a_page_past_the_budget_to_sort_is_the_statements() {
        const ROWS: i64 = 4_000;
        let dir = TempDir::new().expect("tempdir");
        let uri = dir.path().to_str().expect("utf8 path");
        let rows = RecordBatch::try_from_iter([(
            "n",
            Arc::new(Int64Array::from_iter_values(
                (0..ROWS).map(|n| n * 7919 % ROWS),
            )) as ArrayRef,
        )])
        .expect("rows");
        connect(uri)
            .expect("connect")
            .create_table("t", rows.schema(), IndexSpec::new())
            .expect("create")
            .append(&rows, None)
            .expect("append");
        let page = "SELECT n FROM t ORDER BY n LIMIT 5";
        // Room for the column's 8 bytes a row, and not for the rows' positions too.
        for (budget, walked) in [(1 << 26, true), (ROWS as u64 * 16, false)] {
            let options = ConnectOptions::new().with_connection_memory_budget_bytes(budget);
            let conn = connect_with(uri, options).expect("connect");
            // The first ask opens the file.
            let _ = conn.query_sql("SELECT n FROM t LIMIT 1");
            assert_eq!(walked_as_planned(&conn, page), walked, "{budget} bytes");
        }
    }

    /// A condition of up to as many parts as a statement may have, and past it, is
    /// answered as its statement is, on a thread of 1 MiB. A page and a count are
    /// read without a plan up to [`MAX_NESTED_EXPRS`].
    #[test]
    fn a_condition_of_very_many_parts_fits_the_callers_stack() {
        const STACK_BYTES: usize = 1024 * 1024;
        let (conn, _dir) = catalog();
        // An ordered page is walked once its files are open.
        conn.query_sql("SELECT n FROM u LIMIT 1").expect("open");
        let answer = |sql: String| {
            thread::scope(|scope| {
                thread::Builder::new()
                    .stack_size(STACK_BYTES)
                    .spawn_scoped(scope, || walked_as_planned(&conn, &sql))
                    .expect("spawn")
                    .join()
                    .expect("answered")
            })
        };
        for (parts, walked) in [
            (10, true),
            (MAX_NESTED_EXPRS - 1, true),
            (MAX_NESTED_EXPRS, false),
            (500, false),
            (1000, false),
            (MAX_PREDICATE_CONNECTIVES + 1, false),
            (100_000, false),
        ] {
            // The first may be simplified to one list, and the second keeps its depth.
            let equal = |n: usize| format!("n = {}", n * 3);
            let ranges = |n: usize| match n % 2 {
                0 => format!("n < {n}"),
                _ => format!("f > {n}"),
            };
            for part in [&equal as &dyn Fn(usize) -> String, &ranges] {
                let condition = (0..parts).map(part).collect::<Vec<_>>().join(" OR ");
                for sql in [
                    format!("SELECT n FROM u WHERE {condition} ORDER BY n LIMIT 9"),
                    format!("SELECT COUNT(*) FROM u WHERE {condition}"),
                ] {
                    let what = &sql[..40];
                    // The plan of a statement is kept, and copied when it is asked again.
                    for ask in 1..=3 {
                        let direct = answer(sql.clone());
                        assert_eq!(direct, walked, "{what}, {parts} parts, ask {ask}");
                    }
                }
            }
        }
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
                    assert!(walked_as_planned(&conn, &sql), "{sql}");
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
            handle.block_on_query(handle.rows_where(&pinned, &keep, &[], 9, &[name]))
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

        // Declined once its rows are read, for the zeros among them.
        let zeros = Arc::new(Float64Array::from(vec![0.0, -0.0])) as ArrayRef;
        let rows = RecordBatch::try_from_iter([("f", zeros)]).expect("rows");
        conn.create_table("zeros", rows.schema(), IndexSpec::new())
            .expect("create")
            .append(&rows, None)
            .expect("append");
        conn.query_sql("SELECT f FROM zeros LIMIT 1").expect("open");
        let page = "SELECT f FROM zeros WHERE f >= 0.0 ORDER BY f LIMIT 5";
        let (_, declined) = with_op_stats(|| conn.query_sql(page).expect("page"));
        assert_eq!(declined.superfiles_considered, 1);
        assert_eq!(declined.presence_pruning_survived, 1);
    }

    /// A superfile of more rows than a walk reads is the statement's, even
    /// with no filter.
    #[test]
    fn a_page_of_a_superfile_past_the_walk_is_planned() {
        let (conn, _dir) = catalog();
        assert!(!walked_as_planned(&conn, "SELECT n FROM big LIMIT 10"));
    }
}
