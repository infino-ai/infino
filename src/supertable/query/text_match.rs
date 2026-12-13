// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! `text_match(column, query [, mode])`: a token match as a `WHERE`
//! predicate.
//!
//! ## Why
//!
//! `token_match` is a table function, so a filter that combines a text
//! match with anything else has to join it back by id:
//!
//! ```sql
//! SELECT * FROM t
//! WHERE ts > '2023-01-03' AND (
//!   _id IN (SELECT _id FROM token_match('title', 'rust'))
//!   OR _id IN (SELECT _id FROM token_match('body', 'rust')))
//! LIMIT 10
//! ```
//!
//! Each subquery collects the id of every matching row before the join can
//! start, so `LIMIT` cannot stop it early, a common term holds every one of
//! its rows' ids in memory at once, and the scan reads every row to probe
//! the join. `text_match` says the same thing as a predicate on the row:
//!
//! ```sql
//! SELECT * FROM t
//! WHERE ts > '2023-01-03' AND (text_match(title, 'rust') OR text_match(body, 'rust'))
//! LIMIT 10
//! ```
//!
//! On a column indexed by `standard`, the scan answers it exactly from the
//! term dictionary and the postings: each query token is one dictionary
//! key, and its postings are the rows (see `candidate::ExactFilter`). The
//! scan then decodes only those rows, intersects them with whatever else
//! the `WHERE` bounds, and stops at the `LIMIT`. A phrase is answered
//! exactly from the column's token positions. Without positions, the scan
//! returns the rows holding its words and DataFusion checks the phrase on
//! them, which costs about a scan of that text. A file written before the
//! column had positions has its rows checked by the scan instead.
//!
//! ## What it means
//!
//! `text_match(column, query, mode)` is true when the value of `column`,
//! split by the `standard` analyzer, holds every (`'and'`) or any (`'or'`,
//! the default, as `token_match`'s) of the words and phrases of `query`. A
//! phrase is two or more tokens in double quotes, and a value holds it when
//! those tokens stand next to each other, in order: `'"pope leo"'` holds for
//! `Pope Leo XIV`, not for `leo the pope`. Outside quotes, `+`, `-` and an
//! unpaired quote are separators, as in the text. A query with no token
//! matches nothing, and a NULL value is NULL, so `WHERE` drops it.
//!
//! Row by row, the function tokenizes each value with `standard`. The scan
//! uses the postings instead only where they give the same answer: a column
//! whose index was built with `standard`. Under any other analyzer (a
//! stemmer, stopwords) the postings would disagree with the definition, so
//! the scan leaves the predicate to DataFusion, which calls the function on
//! each row.
//!
//! ## A `pattern` or `split_by_non_alpha` column
//!
//! On a column indexed by `pattern`, the value and the query are both split
//! by `pattern` instead, so `text_match(host, 'google')` holds for
//! `www.google.com`, as a search on that column does. A `split_by_non_alpha`
//! column is split by `split_by_non_alpha` the same way, so
//! `text_match(body, 'email')` holds for `send_email`. What follows says
//! `pattern`; it holds for both. The column's analyzer
//! is bound into the call when the statement is analyzed ([`BindTextMatch`]):
//! the call's column is followed down the plan to the table it is read from
//! (a table's scan, or a search function's rows), and the call is replaced
//! by one of a [`TextMatchFunc`] fixed to that column's analyzer. The scan
//! then answers it from the `pattern` postings, and any row it checks by
//! text is checked by `pattern` too. A `keyword` column, a column of no
//! index, and a column that is computed or comes from more than one table
//! keep `standard`, as before.

use std::{
    borrow::Cow,
    collections::HashSet,
    hash::{Hash, Hasher},
    sync::Arc,
};

use arrow_array::{
    Array, ArrayRef, BooleanArray, LargeStringArray, StringArray, StringViewArray,
    builder::BooleanBuilder,
};
use arrow_schema::DataType;
use datafusion::{
    common::{
        Column, ScalarValue,
        config::ConfigOptions,
        exec_err, plan_err,
        tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion},
    },
    datasource::DefaultTableSource,
    error::Result as DfResult,
    execution::context::SessionContext,
    logical_expr::{
        ColumnarValue, Distinct as DistinctPlan, Expr, LogicalPlan, ScalarFunctionArgs, ScalarUDF,
        ScalarUDFImpl, Signature, TableSource, TypeSignature, Volatility, expr::ScalarFunction,
        utils::grouping_set_to_exprlist,
    },
    optimizer::AnalyzerRule,
};

use crate::{
    superfile::fts::{
        analysis::Analyzer,
        fuzzy_term::FuzzyTerm,
        reader::{BoolMode, distinct_members, sloppy::SloppyMatcher},
        tokenize::{
            PatternTokenizer, Phrase, SplitByNonAlphaTokenizer, StandardTokenizer, Tokenizer,
            fuzzy_run, phrase_slop, quoted_phrase,
        },
    },
    supertable::query::{exec::common::searched_reader, provider::SupertableProvider},
};

/// SQL name of the token-match predicate.
pub(crate) const TEXT_MATCH_UDF: &str = "text_match";

/// Whether a value must hold every word and phrase of the query or any of
/// them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextMatchMode {
    /// Every word and phrase (`'and'`).
    All,
    /// Any word or phrase (`'or'`, the default).
    Any,
}

impl From<TextMatchMode> for BoolMode {
    fn from(mode: TextMatchMode) -> Self {
        match mode {
            TextMatchMode::All => BoolMode::And,
            TextMatchMode::Any => BoolMode::Or,
        }
    }
}

impl TextMatchMode {
    /// `'and'` / `'or'`, case-insensitive; `None` for anything else.
    fn parse(mode: &str) -> Option<Self> {
        if mode.eq_ignore_ascii_case("and") {
            Some(TextMatchMode::All)
        } else if mode.eq_ignore_ascii_case("or") {
            Some(TextMatchMode::Any)
        } else {
            None
        }
    }
}

/// The analyzer `text_match` splits a column's values and its query by:
/// `pattern` on a `pattern` column, `split_by_non_alpha` on a
/// `split_by_non_alpha` column, `standard` on any other.
pub(crate) fn text_match_analyzer(column: Analyzer) -> Analyzer {
    match column {
        Analyzer::Pattern => Analyzer::Pattern,
        Analyzer::SplitByNonAlpha => Analyzer::SplitByNonAlpha,
        _ => Analyzer::Standard,
    }
}

/// A tokenizer `text_match` splits by, with its inlined scan.
#[derive(Debug, Clone, Copy)]
enum TextTokenizer {
    Standard(StandardTokenizer),
    Pattern(PatternTokenizer),
    SplitByNonAlpha(SplitByNonAlphaTokenizer),
}

impl TextTokenizer {
    fn of(analyzer: Analyzer) -> Self {
        match text_match_analyzer(analyzer) {
            Analyzer::Pattern => Self::Pattern(PatternTokenizer),
            Analyzer::SplitByNonAlpha => Self::SplitByNonAlpha(SplitByNonAlphaTokenizer),
            _ => Self::Standard(StandardTokenizer::new()),
        }
    }

    fn each<F: FnMut(&str)>(&self, text: &str, f: F) {
        match self {
            Self::Standard(tokenizer) => tokenizer.tokenize_each_inline(text, f),
            Self::Pattern(tokenizer) => tokenizer.tokenize_each_inline(text, f),
            Self::SplitByNonAlpha(tokenizer) => tokenizer.tokenize_each_inline(text, f),
        }
    }

    fn as_dyn(&self) -> &dyn Tokenizer {
        match self {
            Self::Standard(tokenizer) => tokenizer,
            Self::Pattern(tokenizer) => tokenizer,
            Self::SplitByNonAlpha(tokenizer) => tokenizer,
        }
    }
}

/// A `text_match` query read by its analyzer: its words and its quoted phrases.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct TextQuery {
    /// The distinct tokens outside quotes, and the lone token of a quote
    /// that holds one.
    pub(crate) words: Vec<String>,
    /// The distinct quoted runs of two or more tokens.
    pub(crate) phrases: Vec<Phrase<String>>,
    /// The distinct fuzzy words (`word~N` outside quotes, see [`FuzzyTerm`]):
    /// a value holds one when it holds a term within its edits of its target.
    pub(crate) fuzzies: Vec<FuzzyTerm>,
    /// Every distinct token, words then phrase terms.
    tokens: Vec<String>,
}

impl TextQuery {
    /// `query` split by `standard`, as [`Self::parse_as`] gives it.
    #[cfg(test)]
    pub(crate) fn parse(query: &str) -> Self {
        Self::parse_as(query, Analyzer::Standard)
    }

    /// `query` split by `analyzer`'s `text_match` tokenizer (see
    /// [`text_match_analyzer`]). Each pair of double quotes, paired left to
    /// right, holds a phrase, or a word if it holds one token. Everything else
    /// is split as the text is, so a query with fewer than two quotes gives
    /// exactly its words. Quotes pair wherever they stand, as in
    /// `token_match`, so two quotes inside words (`צה"ל ארה"ב`) hold a phrase.
    /// For example, `pope "leo xiv" -rome` gives the words `pope` and `rome` and
    /// the phrase `leo xiv`.
    pub(crate) fn parse_as(query: &str, analyzer: Analyzer) -> Self {
        let tokenizer = TextTokenizer::of(analyzer);
        let mut words = Distinct::default();
        let mut phrases = HashSet::new();
        let mut out = Self::default();
        // Outside quotes a run of one token, `~` and an optional number is a
        // fuzzy word, as in Lucene's query syntax; any other run is split into
        // words as the text is.
        let unquoted = |text: &str, words: &mut Distinct, out: &mut Self| {
            // Text with no `~` is split as before, whole: a space only some
            // tokenizers split at (a narrow no-break space inside `10 000`) must
            // not cut it here. With one, runs part at ASCII whitespace, which
            // every tokenizer splits at.
            if !text.contains('~') {
                tokenizer.each(text, |token| words.add(token));
                return;
            }
            for run in text.split_ascii_whitespace() {
                match fuzzy_run(tokenizer.as_dyn(), run) {
                    Some(fuzzy) if !out.fuzzies.contains(&fuzzy) => out.fuzzies.push(fuzzy),
                    Some(_) => {}
                    None => tokenizer.each(run, |token| words.add(token)),
                }
            }
        };
        let mut rest = query;
        while let Some(open) = rest.find('"') {
            let Some(len) = rest[open + 1..].find('"') else {
                break;
            };
            unquoted(&rest[..open], &mut words, &mut out);
            let phrase = quoted_phrase(tokenizer.as_dyn(), &rest[open + 1..open + 1 + len]);
            rest = &rest[open + len + 2..];
            // A `~` right after the closing quote is the phrase's slop, as in
            // Lucene's query syntax, read here so the tokenizer never splits
            // it into a word. A quote of one token is that word, slop or not.
            let mut slop = 0;
            if let Some((read, spans)) = phrase_slop(rest) {
                slop = read;
                rest = &rest[spans..];
            }
            match phrase.terms.as_slice() {
                [] => {}
                [word] => words.add(word),
                _ => {
                    let phrase = Phrase {
                        terms: phrase.terms.into_iter().map(Cow::into_owned).collect(),
                        offsets: phrase.offsets,
                        slop,
                    };
                    if phrases.insert(phrase.clone()) {
                        out.phrases.push(phrase);
                    }
                }
            }
        }
        unquoted(rest, &mut words, &mut out);
        out.words = words.list.clone();
        for term in out.phrases.iter().flat_map(|phrase| &phrase.terms) {
            words.add(term);
        }
        out.tokens = words.list;
        out
    }

    fn is_empty(&self) -> bool {
        self.words.is_empty() && self.phrases.is_empty() && self.fuzzies.is_empty()
    }

    /// A query of these words, phrases and fuzzy words, as if parsed.
    pub(crate) fn of_parts(
        words: Vec<String>,
        phrases: Vec<Phrase<String>>,
        fuzzies: Vec<FuzzyTerm>,
    ) -> Self {
        let mut tokens = Distinct::default();
        for token in words
            .iter()
            .chain(phrases.iter().flat_map(|phrase| phrase.terms.iter()))
        {
            tokens.add(token);
        }
        Self {
            words,
            phrases,
            fuzzies,
            tokens: tokens.list,
        }
    }

    /// Every distinct token, words then phrase terms: a matching row holds all
    /// of them under `'and'`, and at least one under `'or'`.
    pub(crate) fn tokens(&self) -> &[String] {
        &self.tokens
    }
}

/// Strings in first-seen order, each once.
#[derive(Default)]
struct Distinct {
    list: Vec<String>,
    seen: HashSet<String>,
}

impl Distinct {
    fn add(&mut self, token: &str) {
        if self.seen.insert(token.to_owned()) {
            self.list.push(token.to_owned());
        }
    }
}

/// A `text_match(column, query [, mode])` call read off a logical
/// expression.
#[derive(Debug, Clone)]
pub(crate) struct TextMatchCall {
    /// The column's name.
    pub(crate) column: String,
    /// The query, split by [`Self::analyzer`].
    pub(crate) query: TextQuery,
    pub(crate) mode: TextMatchMode,
    /// The analyzer the call splits by: `standard`, or the column's own when
    /// it was bound (see [`TextMatchFunc`]).
    pub(crate) analyzer: Analyzer,
}

/// A `text_match(column, query [, mode])` call read off a logical
/// expression. `None` when `expr` is not such a call, or its column is not
/// a bare column, or its query or mode is not a string literal (DataFusion
/// then evaluates it, and the function reports what is wrong).
pub(crate) fn text_match_call(expr: &Expr) -> Option<TextMatchCall> {
    let Expr::ScalarFunction(ScalarFunction { func, args }) = expr else {
        return None;
    };
    if func.name() != TEXT_MATCH_UDF || !(2..=3).contains(&args.len()) {
        return None;
    }
    let analyzer = func
        .inner()
        .downcast_ref::<TextMatchFunc>()
        .map_or(Analyzer::Standard, |f| f.analyzer);
    let Expr::Column(column) = &args[0] else {
        return None;
    };
    let query = string_literal(&args[1])?;
    let mode = match args.get(2) {
        Some(mode) => TextMatchMode::parse(string_literal(mode)?)?,
        None => TextMatchMode::Any,
    };
    Some(TextMatchCall {
        column: column.name.clone(),
        query: TextQuery::parse_as(query, analyzer),
        mode,
        analyzer,
    })
}

/// Whether `expr` calls `text_match` anywhere in it.
pub(crate) fn holds_text_match(expr: &Expr) -> bool {
    expr.exists(|e| {
        Ok(matches!(
            e,
            Expr::ScalarFunction(ScalarFunction { func, .. }) if func.name() == TEXT_MATCH_UDF
        ))
    })
    .unwrap_or(true)
}

fn string_literal(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Literal(
            ScalarValue::Utf8(Some(s))
            | ScalarValue::LargeUtf8(Some(s))
            | ScalarValue::Utf8View(Some(s)),
            _,
        ) => Some(s),
        _ => None,
    }
}

/// The `text_match` scalar function. The one a session registers splits by
/// `standard`; [`BindTextMatch`] replaces a call on a `pattern` column by one
/// fixed to `pattern`.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct TextMatchFunc {
    signature: Signature,
    /// The analyzer values and the query are split by.
    analyzer: Analyzer,
}

impl Hash for TextMatchFunc {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.signature.hash(state);
        self.analyzer.as_str().hash(state);
    }
}

impl TextMatchFunc {
    /// The function a session registers, which splits by `standard`.
    pub(crate) fn new() -> Self {
        Self::splitting_by(Analyzer::Standard)
    }

    fn splitting_by(analyzer: Analyzer) -> Self {
        Self {
            signature: Signature::one_of(
                vec![TypeSignature::Any(2), TypeSignature::Any(3)],
                Volatility::Immutable,
            ),
            analyzer,
        }
    }
}

/// Register `text_match` on `ctx`.
pub(crate) fn register_text_match(ctx: &SessionContext) {
    ctx.register_udf(ScalarUDF::from(TextMatchFunc::new()));
}

/// Binds each `text_match` call to the analyzer of the column it reads (see
/// [`text_match_analyzer`]): the column is followed down the plan to the
/// table it is read from, a catalog table's scan or a search function's
/// rows, and the call is replaced by one of a [`TextMatchFunc`] fixed to
/// that analyzer. A column it cannot follow to one indexed column, a
/// computed one or one a `UNION` takes from several tables, keeps
/// `standard`.
///
/// An analyzer rule, so it runs on the plan each statement executes, with
/// the snapshot of each table that statement registered, before the
/// optimizer pushes a call into a scan. A kept plan (see
/// [`StatementPlans`](crate::supertable::query::sql::StatementPlans)) is
/// kept before this rule runs, so it is bound again against the tables of
/// each run.
#[derive(Debug, Default)]
pub(crate) struct BindTextMatch;

impl AnalyzerRule for BindTextMatch {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> DfResult<LogicalPlan> {
        bind_plan(plan, &[]).data()
    }

    fn name(&self) -> &str {
        "bind_text_match"
    }
}

/// `plan` with each `text_match` call in it, and in its subqueries, bound
/// (see [`bind_call`]). `outer` holds the inputs of each query `plan` is a
/// subquery of, innermost first, which a correlated call's column is read
/// from.
fn bind_plan(plan: LogicalPlan, outer: &[Scope]) -> DfResult<Transformed<LogicalPlan>> {
    let mut calls = false;
    let mut subqueries = false;
    plan.apply_expressions(|expr| {
        calls |= holds_text_match(expr);
        subqueries |= holds_subquery(expr);
        Ok(if calls && subqueries {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    if !calls && !subqueries {
        return plan.map_children(|child| bind_plan(child, outer));
    }
    let mut scopes = Vec::with_capacity(outer.len() + 1);
    scopes.push(plan.inputs().into_iter().cloned().collect::<Scope>());
    scopes.extend(outer.iter().cloned());
    plan.map_subqueries(|subquery| bind_plan(subquery, &scopes))?
        .transform_sibling(|plan| plan.map_children(|child| bind_plan(child, outer)))?
        .transform_parent(|plan| {
            if calls {
                plan.map_expressions(|expr| expr.transform_up(|expr| bind_call(expr, &scopes)))
            } else {
                Ok(Transformed::no(plan))
            }
        })
}

/// The inputs of one plan node, which its expressions read columns of.
type Scope = Arc<[LogicalPlan]>;

/// Whether `expr` holds a subquery.
fn holds_subquery(expr: &Expr) -> bool {
    expr.exists(|e| {
        Ok(matches!(
            e,
            Expr::Exists(_)
                | Expr::InSubquery(_)
                | Expr::ScalarSubquery(_)
                | Expr::SetComparison(_)
        ))
    })
    .unwrap_or(true)
}

/// `expr`, a `text_match` call on a column, fixed to that column's analyzer;
/// any other expression as it is. `scopes` holds the inputs of the node
/// `expr` is in, then those of each query it is a subquery of, innermost
/// first: a column is read from the first, an outer reference from the
/// nearest enclosing query that has it.
fn bind_call(expr: Expr, scopes: &[Scope]) -> DfResult<Transformed<Expr>> {
    let Expr::ScalarFunction(ScalarFunction { func, args }) = expr else {
        return Ok(Transformed::no(expr));
    };
    let read = match args.first() {
        Some(Expr::Column(column)) => Some(
            scopes
                .first()
                .and_then(|inputs| column_analyzer_in(inputs.iter(), column)),
        ),
        Some(Expr::OuterReferenceColumn(_, column)) => Some(
            scopes
                .iter()
                .skip(1)
                .find(|inputs| inputs.iter().any(|input| input.schema().has_column(column)))
                .and_then(|inputs| column_analyzer_in(inputs.iter(), column)),
        ),
        _ => None,
    };
    let bound = match (func.inner().downcast_ref::<TextMatchFunc>(), read) {
        (Some(current), Some(analyzer)) => {
            let analyzer = analyzer.map_or(Analyzer::Standard, text_match_analyzer);
            (analyzer != current.analyzer).then_some(analyzer)
        }
        _ => None,
    };
    Ok(match bound {
        Some(analyzer) => {
            let func = Arc::new(ScalarUDF::from(TextMatchFunc::splitting_by(analyzer)));
            Transformed::yes(Expr::ScalarFunction(ScalarFunction::new_udf(func, args)))
        }
        None => Transformed::no(Expr::ScalarFunction(ScalarFunction { func, args })),
    })
}

/// The analyzer of the indexed column `column` of the one plan of `inputs`
/// that has it, or `None` when none or more than one does.
fn column_analyzer_in<'a>(
    inputs: impl IntoIterator<Item = &'a LogicalPlan>,
    column: &Column,
) -> Option<Analyzer> {
    let mut holding = inputs
        .into_iter()
        .filter(|input| input.schema().has_column(column));
    let input = holding.next()?;
    if holding.next().is_some() {
        return None;
    }
    column_analyzer(input, column)
}

/// The analyzer of the indexed column that `column` of `plan`'s output
/// comes from, followed through aliases, projections, joins and the nodes that
/// pass their input's columns on, or `None` when it is no indexed column of
/// one table.
fn column_analyzer(plan: &LogicalPlan, column: &Column) -> Option<Analyzer> {
    let index = plan.schema().maybe_index_of_column(column)?;
    match plan {
        LogicalPlan::TableScan(scan) => {
            let name = scan.projected_schema.field(index).name();
            scan_analyzer(scan.source.as_ref(), name)
        }
        LogicalPlan::Projection(projection) => {
            selected_analyzer(&projection.expr[index], &projection.input)
        }
        LogicalPlan::Distinct(DistinctPlan::On(distinct)) => {
            selected_analyzer(&distinct.select_expr[index], &distinct.input)
        }
        LogicalPlan::SubqueryAlias(alias) => {
            column_analyzer(&alias.input, &input_column(&alias.input, index))
        }
        LogicalPlan::Union(union) => {
            let mut each = union
                .inputs
                .iter()
                .map(|input| column_analyzer(input, &input_column(input, index)));
            let first = each.next()??;
            each.all(|analyzer| analyzer == Some(first))
                .then_some(first)
        }
        // Under `GROUPING SETS`, `CUBE` or `ROLLUP` the one group expression
        // is the set, and the output holds each column it groups by once.
        LogicalPlan::Aggregate(aggregate) => {
            match grouping_set_to_exprlist(&aggregate.group_expr)
                .ok()?
                .get(index)
            {
                Some(Expr::Column(inner)) => column_analyzer(&aggregate.input, inner),
                _ => None,
            }
        }
        // An unnested column keeps its name, not its values; a column beside
        // it passes through with its values unchanged.
        LogicalPlan::Unnest(unnest) => {
            let source = *unnest.dependency_indices.get(index)?;
            let unnested = unnest
                .list_type_columns
                .iter()
                .any(|(list, _)| *list == source)
                || unnest.struct_type_columns.contains(&source);
            if unnested {
                return None;
            }
            column_analyzer(&unnest.input, &input_column(&unnest.input, source))
        }
        _ => column_analyzer_in(plan.inputs(), column),
    }
}

/// The analyzer of the column a projection's `expr` selects from `input`,
/// through an alias, or `None` when `expr` computes it.
fn selected_analyzer(expr: &Expr, input: &LogicalPlan) -> Option<Analyzer> {
    let expr = match expr {
        Expr::Alias(alias) => alias.expr.as_ref(),
        expr => expr,
    };
    match expr {
        Expr::Column(inner) => column_analyzer(input, inner),
        _ => None,
    }
}

/// The column at `index` of `plan`'s output.
fn input_column(plan: &LogicalPlan, index: usize) -> Column {
    let (qualifier, field) = plan.schema().qualified_field(index);
    Column::new(qualifier.cloned(), field.name())
}

/// The analyzer the table `source` scans indexes its column `name` by: a
/// catalog table's pinned snapshot, or the table a search function reads.
fn scan_analyzer(source: &dyn TableSource, name: &str) -> Option<Analyzer> {
    let provider = source
        .downcast_ref::<DefaultTableSource>()?
        .table_provider
        .as_ref();
    let manifest = match provider.downcast_ref::<SupertableProvider>() {
        Some(table) => table.manifest(),
        None => searched_reader(provider)?.manifest(),
    };
    manifest.table_schema().fts_analyzer_for(name)
}

fn is_string(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Null
    )
}

/// A literal argument's string, or an error naming the argument.
fn literal_arg<'a>(value: &'a ColumnarValue, what: &str) -> DfResult<Option<&'a str>> {
    match value {
        ColumnarValue::Scalar(
            ScalarValue::Utf8(s) | ScalarValue::LargeUtf8(s) | ScalarValue::Utf8View(s),
        ) => Ok(s.as_deref()),
        ColumnarValue::Scalar(ScalarValue::Null) => Ok(None),
        _ => exec_err!("{TEXT_MATCH_UDF}: the {what} must be a string literal"),
    }
}

/// A value's tokens and positions, in one buffer reused across values, so a
/// phrase check allocates nothing per token.
#[derive(Default)]
struct Positioned {
    /// The tokens, one after another.
    text: String,
    /// Each token's position and its byte range in `text`, by position.
    spans: Vec<(u64, usize, usize)>,
}

impl Positioned {
    fn fill(&mut self, tokenizer: &TextTokenizer, value: &str) {
        self.text.clear();
        self.spans.clear();
        tokenizer
            .as_dyn()
            .tokenize_each_positioned(value, &mut |token, position| {
                let start = self.text.len();
                self.text.push_str(token);
                self.spans.push((position, start, self.text.len()));
            });
    }

    fn tokens(&self) -> impl Iterator<Item = (u64, &str)> {
        self.spans
            .iter()
            .map(|&(position, start, end)| (position, &self.text[start..end]))
    }

    /// Whether these tokens hold `phrase` within `slop`, as the index
    /// matches it ([`SloppyMatcher`]): each distinct term's positions here,
    /// walked the way Lucene walks a sloppy phrase.
    fn holds_sloppy(&self, phrase: &Phrase<String>, slop: u32) -> bool {
        let (distinct, list_at) = distinct_members(&phrase.terms);
        let lists: Vec<Vec<u32>> = distinct
            .iter()
            .map(|term| {
                self.tokens()
                    .filter(|(_, token)| token == term)
                    .map(|(position, _)| u32::try_from(position).unwrap_or(u32::MAX))
                    .collect()
            })
            .collect();
        if lists.iter().any(Vec::is_empty) {
            return false;
        }
        let (matches, _) = SloppyMatcher::default().matches(
            |l| lists[l].as_slice(),
            &list_at,
            &phrase.offsets,
            slop,
            true,
        );
        matches > 0
    }

    fn at(&self, position: u64) -> Option<&str> {
        let i = self
            .spans
            .binary_search_by_key(&position, |&(p, _, _)| p)
            .ok()?;
        let (_, start, end) = self.spans[i];
        Some(&self.text[start..end])
    }
}

/// A query ready to check values, with every token it names for the substring
/// check.
struct Matcher<'q> {
    query: &'q TextQuery,
    tokens: &'q [String],
    mode: TextMatchMode,
}

impl<'q> Matcher<'q> {
    fn new(query: &'q TextQuery, mode: TextMatchMode) -> Self {
        Self {
            query,
            tokens: query.tokens(),
            mode,
        }
    }

    /// Whether `value` holds the query: every word and phrase under `'and'`, any
    /// under `'or'`.
    fn holds(
        &self,
        tokenizer: &TextTokenizer,
        value: &str,
        lowered: &mut String,
        positioned: &mut Positioned,
    ) -> bool {
        if self.query.is_empty() {
            return false;
        }
        // Every token `standard` or `pattern` takes from ASCII text is that
        // text's piece, lowercased: so a query token missing from the lowercased value as a
        // substring is no token of it, and most values are decided without
        // being tokenized. (Non-ASCII text can lowercase into an ASCII token,
        // the Kelvin sign into `k`, so it is always tokenized.) A phrase's
        // terms are among the tokens, so this check is safe for phrases too.
        // A fuzzy word needs no token of the query in the value, so under
        // `'or'` it rules nothing out; under `'and'` the other tokens must
        // still all be there.
        let screen = self.query.fuzzies.is_empty() || self.mode == TextMatchMode::All;
        if screen && value.is_ascii() && self.tokens.iter().all(|t| t.is_ascii()) {
            lowered.clear();
            lowered.push_str(value);
            lowered.make_ascii_lowercase();
            let present = |t: &String| lowered.contains(t.as_str());
            let possible = match self.mode {
                TextMatchMode::Any => self.tokens.iter().any(present),
                TextMatchMode::All => self.tokens.iter().all(present),
            };
            if !possible {
                return false;
            }
        }
        if self.query.phrases.is_empty() && self.query.fuzzies.is_empty() {
            return self.holds_words(tokenizer, value);
        }
        positioned.fill(tokenizer, value);
        let has_word = |word: &String| positioned.tokens().any(|(_, token)| token == word);
        // Any token within the edits: the index keeps at most the closest
        // terms of the whole table (Lucene's cap), which a value alone cannot
        // know, so a row checked here holds every term within the edits.
        let has_fuzzy = |fuzzy: &FuzzyTerm| {
            positioned
                .tokens()
                .any(|(_, token)| fuzzy.edits(token).is_some())
        };
        let has_phrase =
            |phrase: &Phrase<String>| match phrase.slop {
                0 => positioned.tokens().any(|(start, token)| {
                    token == phrase.terms[0]
                        && phrase.terms.iter().zip(&phrase.offsets).skip(1).all(
                            |(term, &offset)| {
                                positioned.at(start + u64::from(offset)) == Some(term.as_str())
                            },
                        )
                }),
                slop => positioned.holds_sloppy(phrase, slop),
            };
        match self.mode {
            TextMatchMode::Any => {
                self.query.words.iter().any(has_word)
                    || self.query.phrases.iter().any(has_phrase)
                    || self.query.fuzzies.iter().any(has_fuzzy)
            }
            TextMatchMode::All => {
                self.query.words.iter().all(has_word)
                    && self.query.phrases.iter().all(has_phrase)
                    && self.query.fuzzies.iter().all(has_fuzzy)
            }
        }
    }

    /// [`Self::holds`] for words only, in one pass that stops once the answer is
    /// known.
    fn holds_words(&self, tokenizer: &TextTokenizer, value: &str) -> bool {
        let words = &self.query.words;
        let mut found = vec![false; words.len()];
        let mut left = words.len();
        let mut done = false;
        tokenizer.each(value, |token| {
            if done {
                return;
            }
            if let Some(i) = words.iter().position(|t| t == token) {
                if !found[i] {
                    found[i] = true;
                    left -= 1;
                }
                done = self.mode == TextMatchMode::Any || left == 0;
            }
        });
        match self.mode {
            TextMatchMode::Any => left < words.len(),
            TextMatchMode::All => left == 0,
        }
    }
}

fn match_strings<'a>(
    values: impl Iterator<Item = Option<&'a str>>,
    len: usize,
    query: &TextQuery,
    mode: TextMatchMode,
    analyzer: Analyzer,
) -> BooleanArray {
    let tokenizer = TextTokenizer::of(analyzer);
    let matcher = Matcher::new(query, mode);
    let mut out = BooleanBuilder::with_capacity(len);
    let mut lowered = String::new();
    let mut positioned = Positioned::default();
    for value in values {
        match value {
            Some(value) => {
                out.append_value(matcher.holds(&tokenizer, value, &mut lowered, &mut positioned))
            }
            None => out.append_null(),
        }
    }
    out.finish()
}

impl ScalarUDFImpl for TextMatchFunc {
    fn name(&self) -> &str {
        TEXT_MATCH_UDF
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> DfResult<DataType> {
        if !(2..=3).contains(&arg_types.len()) {
            return plan_err!("{TEXT_MATCH_UDF} takes (column, query [, mode])");
        }
        if let Some(bad) = arg_types.iter().find(|t| !is_string(t)) {
            return plan_err!("{TEXT_MATCH_UDF} takes string arguments, not {bad}");
        }
        Ok(DataType::Boolean)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DfResult<ColumnarValue> {
        let ScalarFunctionArgs {
            args, number_rows, ..
        } = args;
        let query = literal_arg(&args[1], "query")?;
        let mode = match args.get(2) {
            Some(mode) => match literal_arg(mode, "mode")? {
                Some(mode) => match TextMatchMode::parse(mode) {
                    Some(mode) => mode,
                    None => {
                        return exec_err!(
                            "{TEXT_MATCH_UDF}: mode must be 'and' or 'or', not {mode:?}"
                        );
                    }
                },
                None => return Ok(ColumnarValue::Scalar(ScalarValue::Boolean(None))),
            },
            None => TextMatchMode::Any,
        };
        let Some(query) = query else {
            return Ok(ColumnarValue::Scalar(ScalarValue::Boolean(None)));
        };
        let query = TextQuery::parse_as(query, self.analyzer);
        let column: ArrayRef = match &args[0] {
            ColumnarValue::Array(array) => Arc::clone(array),
            ColumnarValue::Scalar(scalar) => scalar.to_array_of_size(number_rows.max(1))?,
        };
        let result = match column.data_type() {
            DataType::Utf8 => {
                let a = column.as_any().downcast_ref::<StringArray>().expect("utf8");
                match_strings(a.iter(), a.len(), &query, mode, self.analyzer)
            }
            DataType::LargeUtf8 => {
                let a = column
                    .as_any()
                    .downcast_ref::<LargeStringArray>()
                    .expect("large utf8");
                match_strings(a.iter(), a.len(), &query, mode, self.analyzer)
            }
            DataType::Utf8View => {
                let a = column
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .expect("utf8 view");
                match_strings(a.iter(), a.len(), &query, mode, self.analyzer)
            }
            DataType::Null => BooleanArray::new_null(column.len()),
            other => {
                return exec_err!("{TEXT_MATCH_UDF}: the column must be a string, not {other}");
            }
        };
        match &args[0] {
            ColumnarValue::Scalar(_) => Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &result, 0,
            )?)),
            ColumnarValue::Array(_) => Ok(ColumnarValue::Array(Arc::new(result))),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    /// Distinct phrases in the smaller query of the parse-time test.
    const FEW_PHRASES: usize = 4_000;

    /// How many times more phrases the larger query holds.
    const PHRASE_GROWTH: u32 = 4;

    /// The most the parse time may grow by: linear growth is about
    /// [`PHRASE_GROWTH`], a pairwise dedupe about its square.
    const MAX_PARSE_TIME_GROWTH: u32 = 8;

    /// How long parsing `n` distinct ten-word phrases takes.
    fn parse_time(n: usize) -> Duration {
        let query: String = (0..n)
            .map(|i| format!("\"a b c d e f g h i w{i}\" "))
            .collect();
        let start = Instant::now();
        let parsed = TextQuery::parse(&query);
        let elapsed = start.elapsed();
        assert_eq!(parsed.phrases.len(), n);
        elapsed
    }

    fn eval(values: &[Option<&str>], query: &str, mode: TextMatchMode) -> Vec<Option<bool>> {
        match_strings(
            values.iter().copied(),
            values.len(),
            &TextQuery::parse(query),
            mode,
            Analyzer::Standard,
        )
        .iter()
        .collect()
    }

    #[test]
    fn a_value_matches_on_whole_tokens_any_or_all() {
        let values = [
            Some("A monkey and a bear"),
            Some("monkeys only"),
            Some("Jackal!"),
            None,
            Some(""),
        ];
        assert_eq!(
            eval(&values, "monkey jackal", TextMatchMode::Any),
            vec![Some(true), Some(false), Some(true), None, Some(false)]
        );
        assert_eq!(
            eval(&values, "bear MONKEY", TextMatchMode::All),
            vec![Some(true), Some(false), Some(false), None, Some(false)]
        );
    }

    #[test]
    fn the_substring_check_never_drops_a_token() {
        // Mixed case, a token inside punctuation, a cut-length word, and
        // non-ASCII text that lowercases into an ASCII token.
        let long = "x".repeat(300);
        let values = [
            Some("The BBC's REPORT"),
            Some("bbc-funded (BBC)"),
            Some(long.as_str()),
            Some("\u{212A}elvin"),
            Some("Kelvinator"),
        ];
        assert_eq!(
            eval(&values, "bbc's kelvin", TextMatchMode::Any),
            vec![
                Some(true),
                Some(false),
                Some(false),
                Some(true),
                Some(false)
            ]
        );
        assert_eq!(
            eval(&values, &long, TextMatchMode::All),
            vec![
                Some(false),
                Some(false),
                Some(true),
                Some(false),
                Some(false)
            ]
        );
    }

    #[test]
    fn a_query_without_tokens_matches_nothing() {
        assert_eq!(
            eval(&[Some("anything")], " ,; ", TextMatchMode::Any),
            vec![Some(false)]
        );
        assert_eq!(
            eval(&[Some("anything")], "", TextMatchMode::All),
            vec![Some(false)]
        );
    }

    fn phrase(terms: &[&str]) -> Phrase<String> {
        Phrase::adjacent(terms.iter().map(|t| (*t).to_owned()).collect())
    }

    #[test]
    fn a_quoted_run_of_two_tokens_or_more_is_a_phrase() {
        let parsed =
            TextQuery::parse("Pope \"Leo XIV\" visit \"leo xiv\" \"rome\" \"\" +\"a b\" -c");
        assert_eq!(parsed.words, vec!["pope", "visit", "rome", "c"]);
        assert_eq!(
            parsed.phrases,
            vec![phrase(&["leo", "xiv"]), phrase(&["a", "b"])]
        );
        assert_eq!(
            parsed.tokens().to_vec(),
            vec!["pope", "visit", "rome", "c", "leo", "xiv", "a", "b"]
        );
    }

    #[test]
    fn an_unpaired_quote_is_a_separator() {
        let parsed = TextQuery::parse("\"pope leo\" \"leo");
        assert_eq!(parsed.phrases, vec![phrase(&["pope", "leo"])]);
        assert_eq!(parsed.words, vec!["leo"]);
        let parsed = TextQuery::parse("pope\"leo");
        assert!(parsed.phrases.is_empty());
        assert_eq!(parsed.words, vec!["pope", "leo"]);
    }

    #[test]
    fn a_phrase_holds_its_terms_in_order_and_adjacent() {
        let values = [
            Some("Pope Leo XIV"),
            Some("Leo, the pope"),
            Some("pope and leo"),
            Some("POPE-LEO"),
            Some("pope leo"),
            Some("the leo leo pope"),
            None,
        ];
        assert_eq!(
            eval(&values, "\"pope leo\"", TextMatchMode::All),
            vec![
                Some(true),
                Some(false),
                Some(false),
                Some(true),
                Some(true),
                Some(false),
                None
            ]
        );
        // A repeated term must stand at each of its offsets.
        assert_eq!(
            eval(&values, "\"leo leo pope\"", TextMatchMode::Any),
            vec![
                Some(false),
                Some(false),
                Some(false),
                Some(false),
                Some(false),
                Some(true),
                None
            ]
        );
    }

    #[test]
    fn phrases_and_words_combine_under_the_mode() {
        let values = [
            Some("pope leo in rome"),
            Some("pope leo"),
            Some("rome"),
            Some("leo pope rome"),
        ];
        assert_eq!(
            eval(&values, "\"pope leo\" rome", TextMatchMode::All),
            vec![Some(true), Some(false), Some(false), Some(false)]
        );
        assert_eq!(
            eval(&values, "\"pope leo\" rome", TextMatchMode::Any),
            vec![Some(true), Some(true), Some(true), Some(true)]
        );
        assert_eq!(
            eval(&values, "\"pope leo\" \"in rome\"", TextMatchMode::Any),
            vec![Some(true), Some(true), Some(false), Some(false)]
        );
    }

    #[test]
    fn a_phrase_in_non_ascii_text_is_tokenized_not_skipped() {
        // The Kelvin sign lowercases into `k`: the substring check cannot rule
        // the value out, so it is tokenized.
        assert_eq!(
            eval(
                &[Some("\u{212A}elvin scale")],
                "\"kelvin scale\"",
                TextMatchMode::All
            ),
            vec![Some(true)]
        );
    }

    /// `text_match` reads a phrase's slop as the search parser does, and the
    /// row check holds a value exactly when the words fall within it, in
    /// either order (Lucene's sloppy phrase).
    #[test]
    fn a_sloppy_phrase_is_read_and_checked_within_its_slop() {
        let q = TextQuery::parse("\"failed order\"~2 x");
        assert_eq!(q.phrases.len(), 1);
        assert_eq!(q.phrases[0].terms, vec!["failed", "order"]);
        assert_eq!(q.phrases[0].slop, 2);
        assert_eq!(q.words, vec!["x"]);
        assert_eq!(TextQuery::parse("\"failed order\"~").phrases[0].slop, 0);
        // The same words at another slop are another phrase.
        assert_eq!(TextQuery::parse("\"a b\" \"a b\"~1").phrases.len(), 2);
        let values = [
            Some("failed to place order"),
            Some("failed order"),
            Some("order failed"),
            Some("failed a b c order"),
            Some("order x failed"),
        ];
        assert_eq!(
            eval(&values, "\"failed order\"~2", TextMatchMode::Any),
            vec![Some(true), Some(true), Some(true), Some(false), Some(false)]
        );
        assert_eq!(
            eval(&values, "\"failed order\"~3", TextMatchMode::Any),
            vec![Some(true), Some(true), Some(true), Some(true), Some(true)]
        );
        assert_eq!(
            eval(&values, "\"failed order\"", TextMatchMode::Any),
            vec![
                Some(false),
                Some(true),
                Some(false),
                Some(false),
                Some(false)
            ]
        );
    }

    #[test]
    fn parse_time_grows_linearly_with_the_phrases() {
        let few = parse_time(FEW_PHRASES);
        let many = parse_time(FEW_PHRASES * PHRASE_GROWTH as usize);
        assert!(many < few * MAX_PARSE_TIME_GROWTH, "{few:?} then {many:?}");
    }

    #[test]
    fn quoted_runs_read_as_the_search_parser_reads_them() {
        let query = "\"Pope Leo\" x \"the  end\" \"a-b, c\"";
        let search: Vec<Phrase<String>> = StandardTokenizer::new()
            .parse(query)
            .positive_phrases
            .into_iter()
            .map(|p| Phrase {
                terms: p.terms.into_iter().map(Cow::into_owned).collect(),
                offsets: p.offsets,
                slop: p.slop,
            })
            .collect();
        assert_eq!(TextQuery::parse(query).phrases, search);
    }

    #[test]
    fn query_words_are_the_standard_tokens_once_each() {
        assert_eq!(
            TextQuery::parse("Rust rust, \"async\" +runtime").words,
            vec!["rust", "async", "runtime"]
        );
        // Outside a pair of quotes the query is split as the text is: a lone
        // quote inside a word keeps the word whole, and so does a narrow
        // no-break space inside a number, beside a phrase or not.
        assert_eq!(
            TextQuery::parse("\u{5E6}\u{5D4}\"\u{5DC} 10\u{202F}000").words,
            vec!["\u{5E6}\u{5D4}\"\u{5DC}", "10\u{202F}000"]
        );
        let quoted = TextQuery::parse("10\u{202F}000 \"pope leo\"");
        assert_eq!(quoted.words, vec!["10\u{202F}000"]);
        assert_eq!(quoted.phrases, vec![phrase(&["pope", "leo"])]);
        // So it is beside a fuzzy word.
        let fuzzy = TextQuery::parse("10\u{202F}000 pope~1");
        assert_eq!(fuzzy.words, vec!["10\u{202F}000"]);
        assert_eq!(fuzzy.fuzzies.len(), 1);
    }
}
