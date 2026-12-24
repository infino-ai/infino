// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The JSON functions on a `json_path` column, answered from its index.
//!
//! A column indexed by `json_path` holds, beside its `standard` words, a term
//! for every node's path and what the node holds (see
//! `superfile::fts::json_path`). The scan lowers these `WHERE` shapes on such
//! a column to lookups of those terms:
//!
//! | predicate | rows looked up |
//! | --- | --- |
//! | `json_contains(col, k1, k2, ...)` | the path exists |
//! | `json_get_str(col, k...) = 'v'`, `IN ('v1', ...)` | a string at the path with the value's head |
//! | `json_get_str(col, k...) LIKE 'p%'` | strings at the path starting with `p` (a dictionary prefix scan) |
//! | `json_get_str(col, k...) IS NOT NULL` | the path exists |
//! | `text_match(json_get_str(col, k...), 'q' [, mode])` | the query's words in a string at the path |
//!
//! A predicate that holds only where a JSON function reads a value is looked
//! up as the path's presence: a comparison (`=`, `<>`, `<`, `<=`, `>`, `>=`,
//! `BETWEEN`) of `json_get_int`, `json_get_float`, `json_get_bool` or
//! `json_get_str` with a literal, `IS NOT NULL` of one, or `json_get_bool`
//! alone or under `NOT`. A superfile whose blooms lack the path is skipped,
//! and where few of a superfile's rows hold the path, the function runs on
//! those rows alone; where most do, the scan's selectivity gate reads every
//! row instead.
//!
//! Each path argument must be a string literal (a key) or a non-negative
//! integer literal (an array position, looked up as any element). A string
//! that spells an integer is left to the function: where it reaches an array
//! the functions read it as a position, so it may be either step. Every
//! lookup is `term OR unindexed`, the marker of a document the index left
//! partly unread, so the rows looked up hold every row the predicate does.
//! The scan reports these filters `Inexact`, so the function itself still
//! runs above the scan on the rows looked up, and a query returns exactly
//! the rows it returns without the index.
//!
//! On a path of keys and of positions the index spells, those of the
//! first elements of an array (a positioned path, see
//! `superfile::fts::json_path`), these four shapes are answered exactly instead
//! ([`exact_json`]): `json_contains`, a `json_get_str` equality or list of
//! values no longer than a string's head less a character, a prefix `LIKE`,
//! and `IS NOT NULL` (any string at the path). A presence term is written
//! for every node, of any kind, and a string term for every string, under
//! exactly the steps the function takes, so a row holding the term holds the
//! path or the value, and a row without it does not, unless the index left
//! the row partly unread. Those rows, the ones holding [`UNINDEXED_TERM`],
//! are checked against their text, and the rest need no function above the
//! scan: a count of them reads no JSON. A file analyzed before the index
//! wrote positioned paths reads a positioned term's `[]` term in its place,
//! and checks all of its rows against their text. A row with no string at
//! the path makes `json_get_str` NULL, which a `NOT` of the comparison does
//! not keep, so those two are never negated by the index (see
//! [`LeafKind::negates`]).

use std::{collections::HashSet, sync::Arc};

use datafusion::{
    logical_expr::{
        Expr, Operator,
        expr::{InList, Like, ScalarFunction},
        utils::split_conjunction,
    },
    scalar::ScalarValue,
};

use crate::{
    superfile::fts::{
        analysis::Analyzer,
        json_path::{
            JSON_PATH_TOKENIZER, PathStep, PrefixLookup, UNINDEXED_TERM, encode_path,
            encode_positioned_path, escaped_term, exists_term, string_is_its_head, string_prefix,
            string_term,
        },
        tokenize::Tokenizer,
    },
    supertable::{
        query::{
            candidate::{
                CandidatePlan, ExactContains, ExactFilter, LeafKind, LikeToken, like_prefix,
            },
            prune::PruneLeaf,
            text_match::{TextMatchMode, text_match_parts},
        },
        schema::FieldId,
    },
};

/// SQL name of the function that tests a path for presence.
const JSON_CONTAINS_UDF: &str = "json_contains";

/// SQL name of the function that reads a string at a path.
const JSON_GET_STR_UDF: &str = "json_get_str";

/// SQL name of the function that reads a boolean at a path.
const JSON_GET_BOOL_UDF: &str = "json_get_bool";

/// The functions that read one value at a path, NULL where there is none:
/// a predicate that holds only on a value holds only where the path exists.
const JSON_GET_UDFS: [&str; 4] = [
    "json_get_int",
    "json_get_float",
    JSON_GET_BOOL_UDF,
    JSON_GET_STR_UDF,
];

/// What the lowering asks of the table: which columns have a full-text
/// index, the tokenizer each is indexed by, and a column's table field id.
pub(crate) struct JsonColumns<'a, 'b> {
    pub(crate) fts: &'a HashSet<&'b str>,
    pub(crate) resolve: &'a dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
    pub(crate) field_id: &'a dyn Fn(&str) -> Option<FieldId>,
}

/// A JSON function's column and path, read off its arguments.
struct JsonPathRef<'e> {
    column: &'e str,
    /// Every position read as any element: a superset of the rows.
    path: String,
    /// The path as the function steps it, its positions spelled: `None`
    /// when a position is past those the index spells.
    positioned: Option<String>,
}

impl JsonColumns<'_, '_> {
    /// `expr` as a call of `name` on a `json_path` column with a literal
    /// path of one or more steps; `None` for any other expression.
    fn call<'e>(&self, expr: &'e Expr, name: &str) -> Option<JsonPathRef<'e>> {
        let Expr::ScalarFunction(ScalarFunction { func, args }) = expr else {
            return None;
        };
        if func.name() != name {
            return None;
        }
        let (Expr::Column(column), steps) = args.split_first()? else {
            return None;
        };
        if steps.is_empty() || !self.fts.contains(column.name.as_str()) {
            return None;
        }
        if (self.resolve)(&column.name)?.name() != JSON_PATH_TOKENIZER {
            return None;
        }
        let steps = steps
            .iter()
            .map(path_step)
            .collect::<Option<Vec<PathStep<'_>>>>()?;
        Some(JsonPathRef {
            column: &column.name,
            path: encode_path(&steps),
            positioned: encode_positioned_path(&steps),
        })
    }

    /// `expr`, or the one expression a cast wraps, as a call of any of
    /// [`JSON_GET_UDFS`]: a cast of NULL is NULL, so a comparison of the cast
    /// holds only where the call reads a value.
    fn value_call<'e>(&self, expr: &'e Expr) -> Option<JsonPathRef<'e>> {
        let expr = match expr {
            Expr::Cast(cast) => cast.expr.as_ref(),
            Expr::TryCast(cast) => cast.expr.as_ref(),
            expr => expr,
        };
        JSON_GET_UDFS.iter().find_map(|name| self.call(expr, name))
    }

    /// Rows of `column` holding any of `terms`, or a document the index left
    /// partly unread.
    fn any_of(&self, column: &str, mut terms: Vec<String>) -> CandidatePlan {
        terms.push(UNINDEXED_TERM.to_owned());
        terms.sort_unstable();
        terms.dedup();
        CandidatePlan::TermsAny {
            column: column.to_owned(),
            field: (self.field_id)(column),
            terms,
        }
    }

    /// Rows of `column` holding `term`, or a document the index left partly
    /// unread.
    fn holding(&self, column: &str, term: String) -> CandidatePlan {
        self.any_of(column, vec![term])
    }
}

/// One path argument as the JSON functions read it: a string is a key, a
/// non-negative integer an array position. `None` for anything else (a
/// null, a negative or other-typed number, an expression), which the
/// function itself answers, and for a string that spells an integer: the
/// functions read it as a position where it reaches an array, so it is
/// either step, which one only the document says.
fn path_step(arg: &Expr) -> Option<PathStep<'_>> {
    match arg {
        Expr::Literal(
            ScalarValue::Utf8(Some(key))
            | ScalarValue::LargeUtf8(Some(key))
            | ScalarValue::Utf8View(Some(key)),
            _,
        ) if !spells_position(key) => Some(PathStep::Key(key)),
        Expr::Literal(ScalarValue::Int64(Some(i)), _) => u64::try_from(*i).ok().map(PathStep::At),
        Expr::Literal(ScalarValue::UInt64(Some(i)), _) => Some(PathStep::At(*i)),
        _ => None,
    }
}

/// Whether a key spells an array position, which the JSON functions read it
/// as where it reaches an array.
pub(crate) fn spells_position(key: &str) -> bool {
    key.parse::<i64>().is_ok()
}

/// A non-null string literal's text.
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

/// `expr` as an exact filter on a `json_path` column, when it is one of
/// the shapes the index answers exactly on a positioned path (see the
/// module docs): `json_contains`, a string equality or list, and a prefix
/// `LIKE`. `None` for anything else, and for a path with a position past
/// those the index spells, which it reads as any element, a superset of
/// the rows.
pub(crate) fn exact_json(
    expr: &Expr,
    fts: &HashSet<&str>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> Option<ExactFilter> {
    let cols = JsonColumns {
        fts,
        resolve,
        field_id: &|_| None,
    };

    let leaf = |call: &JsonPathRef<'_>, needle: String, kind: LeafKind| {
        ExactFilter::Contains(ExactContains {
            column: call.column.to_owned(),
            needle,
            kind,
            flag: None,
        })
    };
    // A string term is the value itself only when no longer string has the
    // same head.
    let value = |call: &JsonPathRef<'_>, value: &str| {
        string_is_its_head(value)
            .then(|| leaf(call, string_term(&call.path, value), LeafKind::JsonValue))
    };
    match expr {
        Expr::ScalarFunction(_) => {
            let call = positioned_call(&cols, expr, JSON_CONTAINS_UDF)?;
            Some(leaf(&call, exists_term(&call.path), LeafKind::JsonPath))
        }
        Expr::BinaryExpr(be) if be.op == Operator::Eq => {
            let (call, literal) = match (be.left.as_ref(), be.right.as_ref()) {
                (call, Expr::Literal(..)) => (call, be.right.as_ref()),
                (Expr::Literal(..), call) => (call, be.left.as_ref()),
                _ => return None,
            };
            let call = positioned_call(&cols, call, JSON_GET_STR_UDF)?;
            value(&call, string_literal(literal)?)
        }
        Expr::InList(InList {
            expr,
            list,
            negated: false,
        }) => {
            let call = positioned_call(&cols, expr, JSON_GET_STR_UDF)?;
            let mut values = list
                .iter()
                .map(|item| value(&call, string_literal(item)?))
                .collect::<Option<Vec<ExactFilter>>>()?;
            match values.len() {
                1 => values.pop(),
                _ => Some(ExactFilter::Or(values)),
            }
        }
        Expr::Like(Like {
            negated: false,
            expr,
            pattern,
            escape_char,
            case_insensitive: false,
        }) => {
            let call = positioned_call(&cols, expr, JSON_GET_STR_UDF)?;
            let (literal, open) = like_prefix(string_literal(pattern)?, *escape_char)?;
            if !open {
                return value(&call, &literal);
            }
            // A string starts with a prefix of at most a head's length
            // exactly when its head does: the head is the longest prefix of
            // at most that length ending on a character boundary, and the
            // prefix ends on one.
            match string_prefix(&call.path, &literal) {
                PrefixLookup::Prefix(head) => Some(leaf(&call, head, LeafKind::JsonPrefix)),
                PrefixLookup::Exact(_) => None,
            }
        }
        // Any string at the path: the strings starting with nothing.
        Expr::IsNotNull(inner) => {
            let call = positioned_call(&cols, inner, JSON_GET_STR_UDF)?;
            match string_prefix(&call.path, "") {
                PrefixLookup::Prefix(head) => Some(leaf(&call, head, LeafKind::JsonPrefix)),
                PrefixLookup::Exact(_) => None,
            }
        }
        _ => None,
    }
}

/// `expr` as a call of `name` on a `json_path` column whose path has a
/// positioned spelling, that spelling as its `path`.
fn positioned_call<'e>(
    cols: &JsonColumns<'_, '_>,
    expr: &'e Expr,
    name: &str,
) -> Option<JsonPathRef<'e>> {
    let call = cols.call(expr, name)?;
    Some(JsonPathRef {
        column: call.column,
        path: call.positioned?,
        positioned: None,
    })
}

/// `expr` lowered to a lookup on a `json_path` column's index, or `None`
/// when it is none of the shapes in the module docs.
pub(crate) fn json_leaf(expr: &Expr, cols: &JsonColumns<'_, '_>) -> Option<CandidatePlan> {
    match expr {
        Expr::ScalarFunction(_) => {
            if let Some(call) = cols.call(expr, JSON_CONTAINS_UDF) {
                return Some(cols.holding(call.column, exists_term(&call.path)));
            }
            text_match_leaf(expr, cols)
        }
        Expr::BinaryExpr(be) if be.op == Operator::Eq => {
            let (call, value) = match (be.left.as_ref(), be.right.as_ref()) {
                (call, Expr::Literal(..)) => (call, be.right.as_ref()),
                (Expr::Literal(..), call) => (call, be.left.as_ref()),
                _ => return None,
            };
            let call = cols.call(call, JSON_GET_STR_UDF)?;
            let value = string_literal(value)?;
            Some(cols.holding(call.column, string_term(&call.path, value)))
        }
        Expr::InList(InList {
            expr,
            list,
            negated: false,
        }) => {
            let call = cols.call(expr, JSON_GET_STR_UDF)?;
            let terms = list
                .iter()
                .map(|item| string_literal(item).map(|v| string_term(&call.path, v)))
                .collect::<Option<Vec<String>>>()?;
            Some(cols.any_of(call.column, terms))
        }
        Expr::Like(like) => like_leaf(like, cols),
        // A value at the path: its presence bounds the rows.
        Expr::IsNotNull(inner) => {
            let call = cols.call(inner, JSON_GET_STR_UDF)?;
            Some(cols.holding(call.column, exists_term(&call.path)))
        }
        _ => None,
    }
}

/// `expr`, a predicate that holds only where a JSON function reads a value
/// at its path, lowered to that path's presence: a comparison of any of
/// [`JSON_GET_UDFS`] with a literal, `IS NOT NULL` of one, or
/// `json_get_bool` alone or under `NOT`. `None` for any other expression.
///
/// It skips a superfile whose blooms lack the path, and selects the rows
/// holding the path in one where few do: a path the superfile did not type
/// is then parsed on those rows only.
pub(crate) fn value_presence(expr: &Expr, cols: &JsonColumns<'_, '_>) -> Option<CandidatePlan> {
    let call = match expr {
        Expr::ScalarFunction(_) => cols.call(expr, JSON_GET_BOOL_UDF)?,
        Expr::Not(inner) => cols.call(inner, JSON_GET_BOOL_UDF)?,
        Expr::IsNotNull(inner) => cols.value_call(inner)?,
        Expr::BinaryExpr(be)
            if matches!(
                be.op,
                Operator::Eq
                    | Operator::NotEq
                    | Operator::Lt
                    | Operator::LtEq
                    | Operator::Gt
                    | Operator::GtEq
            ) =>
        {
            match (be.left.as_ref(), be.right.as_ref()) {
                (call, Expr::Literal(..)) | (Expr::Literal(..), call) => cols.value_call(call)?,
                _ => return None,
            }
        }
        Expr::Between(between)
            if matches!(between.low.as_ref(), Expr::Literal(..))
                && matches!(between.high.as_ref(), Expr::Literal(..)) =>
        {
            cols.value_call(&between.expr)?
        }
        _ => return None,
    };
    Some(cols.holding(call.column, exists_term(&call.path)))
}

/// `json_get_str(col, k...) LIKE 'p%'`: a case-sensitive pattern that is
/// one literal and a single trailing `%`, or a literal alone (an equality).
fn like_leaf(like: &Like, cols: &JsonColumns<'_, '_>) -> Option<CandidatePlan> {
    let Like {
        negated,
        expr,
        pattern,
        escape_char,
        case_insensitive,
    } = like;
    if *negated || *case_insensitive {
        return None;
    }
    let call = cols.call(expr, JSON_GET_STR_UDF)?;
    let (literal, open) = like_prefix(string_literal(pattern)?, *escape_char)?;
    if !open {
        return Some(cols.holding(call.column, string_term(&call.path, &literal)));
    }
    if literal.is_empty() {
        // Every string at the path: its presence bounds them.
        return Some(cols.holding(call.column, exists_term(&call.path)));
    }
    let strings = match string_prefix(&call.path, &literal) {
        PrefixLookup::Exact(term) => return Some(cols.holding(call.column, term)),
        PrefixLookup::Prefix(head) => CandidatePlan::TermsLike {
            column: call.column.to_owned(),
            field: (cols.field_id)(call.column),
            tokens: vec![LikeToken {
                text: head,
                open_left: false,
                open_right: true,
            }],
            fold: false,
        },
    };
    Some(CandidatePlan::Or(vec![
        strings,
        cols.any_of(call.column, Vec::new()),
    ]))
}

/// `text_match(json_get_str(col, k...), 'query' [, mode])`: a node at the
/// path, and the query's words among the document's bare words, or a
/// string at the path whose words the bare words may not hold (one written
/// with an escape; see the `json_path` module docs). A phrase is looked up
/// by its words; a query with a fuzzy word is not lowered.
fn text_match_leaf(expr: &Expr, cols: &JsonColumns<'_, '_>) -> Option<CandidatePlan> {
    let (subject, query, mode, analyzer) = text_match_parts(expr)?;
    // The bare words are split as `standard` splits them, the analyzer the
    // call splits by on any subject but a bound column.
    if analyzer != Analyzer::Standard || !query.fuzzies.is_empty() {
        return None;
    }
    let call = cols.call(subject, JSON_GET_STR_UDF)?;
    let atoms: Vec<Vec<String>> = query
        .words
        .iter()
        .map(|word| vec![word.clone()])
        .chain(query.phrases.iter().map(|phrase| phrase.terms.clone()))
        .collect();
    if atoms.is_empty() {
        return None;
    }
    let field = (cols.field_id)(call.column);
    let all_of = |tokens: Vec<String>| CandidatePlan::TermsAll {
        column: call.column.to_owned(),
        field,
        tokens,
    };
    // Each way to match: the words of one atom (all the atoms, under
    // `and`), each beside the path's presence, so the lookup stays an `OR`
    // of conjunctions, which superfile pruning reads.
    let words = match mode {
        TextMatchMode::All => vec![all_of(atoms.into_iter().flatten().collect())],
        TextMatchMode::Any if atoms.iter().all(|atom| atom.len() == 1) => {
            let mut terms: Vec<String> = atoms.into_iter().flatten().collect();
            terms.sort_unstable();
            terms.dedup();
            vec![CandidatePlan::TermsAny {
                column: call.column.to_owned(),
                field,
                terms,
            }]
        }
        TextMatchMode::Any => atoms.into_iter().map(all_of).collect(),
    };
    let present = cols.holding(call.column, exists_term(&call.path));
    // A string written with an escape is at the path, so its term needs
    // no presence beside it.
    let escaped = cols.holding(call.column, escaped_term(&call.path));
    Some(CandidatePlan::Or(
        words
            .into_iter()
            .map(|words| CandidatePlan::And(vec![present.clone(), words]))
            .chain([escaped])
            .collect(),
    ))
}

/// Whether `expr`, or the one expression a cast wraps, reads a value at a
/// literal path of a `json_path` column with one of [`JSON_GET_UDFS`].
pub(crate) fn reads_path_value(
    expr: &Expr,
    fts: &HashSet<&str>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> bool {
    JsonColumns {
        fts,
        resolve,
        field_id: &|_| None,
    }
    .value_call(expr)
    .is_some()
}

/// The manifest prune leaves of every JSON lookup among the conjuncts of
/// `filters`: the term blooms of the terms each looks up (and the lex range
/// of a value prefix), so a superfile that cannot hold a match is skipped
/// before it is opened. An `OR` is lowered by the caller, branch by branch.
pub(crate) fn json_prune_leaves(
    filters: &[Expr],
    fts: &HashSet<&str>,
    resolve: &dyn Fn(&str) -> Option<Arc<dyn Tokenizer>>,
) -> Vec<PruneLeaf> {
    let cols = JsonColumns {
        fts,
        resolve,
        field_id: &|_| None,
    };
    filters
        .iter()
        .flat_map(split_conjunction)
        .filter_map(|conjunct| {
            json_leaf(conjunct, &cols).or_else(|| value_presence(conjunct, &cols))
        })
        .flat_map(|lookup| lookup.survival_leaves())
        .collect()
}

#[cfg(test)]
mod tests {
    use std::slice;

    use datafusion::{
        logical_expr::{ScalarUDF, col, lit},
        prelude::Expr,
    };
    use datafusion_functions_json::udfs::{
        json_contains_udf, json_get_bool_udf, json_get_float_udf, json_get_int_udf,
        json_get_str_udf,
    };

    use super::*;
    use crate::{
        superfile::fts::{
            json_path::{JsonPathTokenizer, STRING_HEAD_BYTES},
            tokenize::StandardTokenizer,
        },
        supertable::query::text_match::TextMatchFunc,
    };

    /// The `json_path` column.
    const DOC: &str = "doc";

    /// A `standard` column.
    const TEXT: &str = "text";

    /// The lookup `expr` lowers to on a table with [`DOC`] and [`TEXT`].
    fn lower(expr: &Expr) -> Option<CandidatePlan> {
        let fts = HashSet::from([DOC, TEXT]);
        let resolve = |column: &str| -> Option<Arc<dyn Tokenizer>> {
            match column {
                DOC => Some(Arc::new(JsonPathTokenizer::default())),
                TEXT => Some(Arc::new(StandardTokenizer)),
                _ => None,
            }
        };
        json_leaf(
            expr,
            &JsonColumns {
                fts: &fts,
                resolve: &resolve,
                field_id: &|_| None,
            },
        )
    }

    /// `json_get_str(column, 'user', 'name')`.
    fn name_of(column: &str) -> Expr {
        json_get_str_udf().call(vec![col(column), lit("user"), lit("name")])
    }

    /// The encoded path `.user.name`.
    fn name_path() -> String {
        encode_path(&[PathStep::Key("user"), PathStep::Key("name")])
    }

    /// Rows of [`DOC`] holding any of `terms` or the unindexed marker.
    fn any(terms: &[String]) -> CandidatePlan {
        let mut terms = terms.to_vec();
        terms.push(UNINDEXED_TERM.to_owned());
        terms.sort_unstable();
        CandidatePlan::TermsAny {
            column: DOC.to_owned(),
            field: None,
            terms,
        }
    }

    /// `text_match(subject, query, mode)`.
    fn text_match(subject: Expr, query: &str, mode: &str) -> Expr {
        ScalarUDF::from(TextMatchFunc::new()).call(vec![subject, lit(query), lit(mode)])
    }

    /// The exact filter `expr` is on a table with [`DOC`] and [`TEXT`].
    fn exact(expr: &Expr) -> Option<ExactFilter> {
        let fts = HashSet::from([DOC, TEXT]);
        let resolve = |column: &str| -> Option<Arc<dyn Tokenizer>> {
            match column {
                DOC => Some(Arc::new(JsonPathTokenizer::default())),
                TEXT => Some(Arc::new(StandardTokenizer)),
                _ => None,
            }
        };
        exact_json(expr, &fts, &resolve)
    }

    /// The exact leaf of `needle`, of `kind`, on [`DOC`].
    fn doc_leaf(needle: String, kind: LeafKind) -> ExactFilter {
        ExactFilter::Contains(ExactContains {
            column: DOC.to_owned(),
            needle,
            kind,
            flag: None,
        })
    }

    #[test]
    fn presence_of_a_key_path_is_exact() {
        let contains = json_contains_udf().call(vec![col(DOC), lit("user"), lit("name")]);
        assert_eq!(
            exact(&contains),
            Some(doc_leaf(exists_term(&name_path()), LeafKind::JsonPath))
        );
        // The first element of an array is looked up under its position,
        // given as either integer type.
        let first = encode_positioned_path(&[PathStep::Key("tags"), PathStep::At(0)])
            .expect("the first element is positioned");
        assert_eq!(first, ".tags[0]");
        for position in [lit(0_i64), lit(0_u64)] {
            let element = json_contains_udf().call(vec![col(DOC), lit("tags"), position]);
            assert_eq!(
                exact(&element),
                Some(doc_leaf(exists_term(&first), LeafKind::JsonPath))
            );
        }
        // A later position reads as any element: a superset, not exact.
        let later = json_contains_udf().call(vec![col(DOC), lit("tags"), lit(1_i64)]);
        assert_eq!(exact(&later), None);
        let nested = json_contains_udf().call(vec![col(DOC), lit("m"), lit(0_i64), lit(1_i64)]);
        assert_eq!(exact(&nested), None);
        // Nor is a column of another analyzer, a path read off a column, or
        // another function.
        let standard = json_contains_udf().call(vec![col(TEXT), lit("user")]);
        assert_eq!(exact(&standard), None);
        let computed = json_contains_udf().call(vec![col(DOC), col(TEXT)]);
        assert_eq!(exact(&computed), None);
        assert_eq!(exact(&name_of(DOC)), None);
    }

    #[test]
    fn a_string_comparison_on_a_key_path_is_exact() {
        let gold = || doc_leaf(string_term(&name_path(), "gold"), LeafKind::JsonValue);
        assert_eq!(exact(&name_of(DOC).eq(lit("gold"))), Some(gold()));
        assert_eq!(exact(&lit("gold").eq(name_of(DOC))), Some(gold()));
        assert_eq!(
            exact(&name_of(DOC).in_list(vec![lit("gold"), lit("tin")], false)),
            Some(ExactFilter::Or(vec![
                gold(),
                doc_leaf(string_term(&name_path(), "tin"), LeafKind::JsonValue),
            ]))
        );
        // `LIKE` with no wildcard is an equality; with a trailing `%`, the
        // strings starting with the literal.
        assert_eq!(exact(&name_of(DOC).like(lit("gold"))), Some(gold()));
        let PrefixLookup::Prefix(head) = string_prefix(&name_path(), "go") else {
            panic!("a short prefix walks the dictionary");
        };
        assert_eq!(
            exact(&name_of(DOC).like(lit("go%"))),
            Some(doc_leaf(head, LeafKind::JsonPrefix))
        );
        // A value as long as a longer string's head may be that head, and a
        // prefix longer than a head is not one: both stay a superset.
        let at_head = "x".repeat(STRING_HEAD_BYTES - 3);
        assert_eq!(exact(&name_of(DOC).eq(lit(at_head.as_str()))), None);
        let shorter = "x".repeat(STRING_HEAD_BYTES - 4);
        assert!(exact(&name_of(DOC).eq(lit(shorter.as_str()))).is_some());
        let past_head = format!("{}%", "x".repeat(STRING_HEAD_BYTES + 1));
        assert_eq!(exact(&name_of(DOC).like(lit(past_head.as_str()))), None);
        // Case-insensitive, a wildcard inside, an array position, or a list
        // holding one long value: not exact.
        assert_eq!(exact(&name_of(DOC).ilike(lit("go%"))), None);
        assert_eq!(exact(&name_of(DOC).like(lit("g%d"))), None);
        let later = json_get_str_udf().call(vec![col(DOC), lit("tags"), lit(1_i64)]);
        assert_eq!(exact(&later.eq(lit("red"))), None);
        // The first element's string is looked up under its position.
        let first = json_get_str_udf().call(vec![col(DOC), lit("tags"), lit(0_i64)]);
        assert_eq!(
            exact(&first.clone().eq(lit("red"))),
            Some(doc_leaf(
                string_term(".tags[0]", "red"),
                LeafKind::JsonValue
            ))
        );
        let PrefixLookup::Prefix(head) = string_prefix(".tags[0]", "re") else {
            panic!("a short prefix walks the dictionary");
        };
        assert_eq!(
            exact(&first.like(lit("re%"))),
            Some(doc_leaf(head, LeafKind::JsonPrefix))
        );
        let list = name_of(DOC).in_list(vec![lit("gold"), lit(at_head.as_str())], false);
        assert_eq!(exact(&list), None);
    }

    #[test]
    fn presence_is_the_path_or_the_marker() {
        // Any position bounds the rows by its `[]` path, which every file
        // holds, whatever its analysis.
        let path = encode_path(&[PathStep::Key("tags"), PathStep::At(0)]);
        for position in [0_i64, 2] {
            let contains = json_contains_udf().call(vec![col(DOC), lit("tags"), lit(position)]);
            assert_eq!(lower(&contains), Some(any(&[exists_term(&path)])));
        }
    }

    #[test]
    fn an_equality_and_a_list_look_up_the_value() {
        let gold = string_term(&name_path(), "gold");
        let silver = string_term(&name_path(), "silver");
        assert_eq!(
            lower(&name_of(DOC).eq(lit("gold"))),
            Some(any(slice::from_ref(&gold)))
        );
        assert_eq!(
            lower(&lit("gold").eq(name_of(DOC))),
            Some(any(slice::from_ref(&gold)))
        );
        assert_eq!(
            lower(&name_of(DOC).in_list(vec![lit("silver"), lit("gold")], false)),
            Some(any(&[gold, silver]))
        );
    }

    #[test]
    fn a_prefix_walks_the_values_under_the_path() {
        let path = name_path();
        let PrefixLookup::Prefix(head) = string_prefix(&path, "al") else {
            panic!("a short prefix is a prefix lookup");
        };
        assert_eq!(
            lower(&name_of(DOC).like(lit("al%"))),
            Some(CandidatePlan::Or(vec![
                CandidatePlan::TermsLike {
                    column: DOC.to_owned(),
                    field: None,
                    tokens: vec![LikeToken {
                        text: head,
                        open_left: false,
                        open_right: true,
                    }],
                    fold: false,
                },
                any(&[]),
            ]))
        );
        assert_eq!(
            lower(&name_of(DOC).like(lit("alice"))),
            Some(any(&[string_term(&path, "alice")]))
        );
        assert_eq!(
            lower(&name_of(DOC).like(lit("%"))),
            Some(any(&[exists_term(&path)]))
        );
    }

    #[test]
    fn a_word_search_is_the_path_and_the_bare_words() {
        let path = name_path();
        let on_path = |words: Vec<CandidatePlan>| {
            CandidatePlan::Or(
                words
                    .into_iter()
                    .map(|words| CandidatePlan::And(vec![any(&[exists_term(&path)]), words]))
                    .chain([any(&[escaped_term(&path)])])
                    .collect(),
            )
        };
        let words = |tokens: &[&str]| CandidatePlan::TermsAll {
            column: DOC.to_owned(),
            field: None,
            tokens: tokens.iter().map(|t| (*t).to_owned()).collect(),
        };
        assert_eq!(
            lower(&text_match(name_of(DOC), "smith alice", "or")),
            Some(on_path(vec![CandidatePlan::TermsAny {
                column: DOC.to_owned(),
                field: None,
                terms: vec!["alice".to_owned(), "smith".to_owned()],
            }]))
        );
        assert_eq!(
            lower(&text_match(name_of(DOC), "Alice smith", "and")),
            Some(on_path(vec![words(&["alice", "smith"])]))
        );
        assert_eq!(
            lower(&text_match(name_of(DOC), r#"lee "alice smith""#, "or")),
            Some(on_path(vec![words(&["lee"]), words(&["alice", "smith"])]))
        );
    }

    #[test]
    fn other_shapes_are_left_to_the_function() {
        let not_lowered = [
            // A column with another analyzer.
            name_of(TEXT).eq(lit("gold")),
            // A path step that is not a literal, or is a negative position.
            json_get_str_udf()
                .call(vec![col(DOC), col(TEXT)])
                .eq(lit("gold")),
            json_contains_udf().call(vec![col(DOC), lit(-1_i64)]),
            // No path at all: the document's root.
            json_contains_udf().call(vec![col(DOC)]),
            // Patterns that are not a head, or fold case, or are negated.
            name_of(DOC).like(lit("%al")),
            name_of(DOC).like(lit("a_c%")),
            name_of(DOC).ilike(lit("al%")),
            name_of(DOC).not_like(lit("al%")),
            name_of(DOC).in_list(vec![lit("gold")], true),
            // A comparison with a non-string, and a fuzzy word.
            name_of(DOC).eq(lit(1_i64)),
            text_match(name_of(DOC), "alise~1", "or"),
        ];
        for expr in not_lowered {
            assert_eq!(lower(&expr), None, "{expr}");
        }
    }

    #[test]
    fn a_value_read_at_a_path_skips_a_superfile_without_the_path() {
        let fts = HashSet::from([DOC]);
        let resolve = |_: &str| -> Option<Arc<dyn Tokenizer>> {
            Some(Arc::new(JsonPathTokenizer::default()))
        };
        let leaves = |expr: Expr| json_prune_leaves(slice::from_ref(&expr), &fts, &resolve);
        let int = json_get_int_udf().call(vec![col(DOC), lit("n")]);
        let float = json_get_float_udf().call(vec![col(DOC), lit("f")]);
        let flag = json_get_bool_udf().call(vec![col(DOC), lit("on")]);
        let text = json_get_str_udf().call(vec![col(DOC), lit("s")]);
        for holds_on_a_value in [
            int.clone().gt(lit(3_i64)),
            lit(3_i64).lt_eq(int.clone()),
            int.clone().not_eq(lit(0_i64)),
            int.clone().between(lit(1_i64), lit(9_i64)),
            float.clone().lt(lit(-1.5)),
            datafusion::logical_expr::cast(float.clone(), arrow_schema::DataType::Int64)
                .eq(lit(2_i64)),
            float.clone().is_not_null(),
            flag.clone(),
            Expr::Not(Box::new(flag.clone())),
            text.clone().gt(lit("m")),
        ] {
            assert!(
                !leaves(holds_on_a_value.clone()).is_empty(),
                "{holds_on_a_value}"
            );
            // The row lookup is left to the scan's statistics.
            assert_eq!(lower(&holds_on_a_value), None, "{holds_on_a_value}");
        }
        // A NULL read holds these too: no path, no skip.
        for holds_without_a_value in [
            int.clone().is_null(),
            Expr::Not(Box::new(int.clone().gt(lit(3_i64)))),
            int.clone().gt(col("n")),
            flag.or(lit(true)),
        ] {
            assert!(
                leaves(holds_without_a_value.clone()).is_empty(),
                "{holds_without_a_value}"
            );
        }
    }

    #[test]
    fn a_lookup_asks_the_blooms_of_its_terms() {
        let fts = HashSet::from([DOC]);
        let resolve = |_: &str| -> Option<Arc<dyn Tokenizer>> {
            Some(Arc::new(JsonPathTokenizer::default()))
        };
        let presence = json_contains_udf().call(vec![col(DOC), lit("tier")]);
        let leaves = json_prune_leaves(&[presence.and(col("n").gt(lit(1_i64)))], &fts, &resolve);
        assert!(!leaves.is_empty());
        assert!(json_prune_leaves(&[col("n").gt(lit(1_i64))], &fts, &resolve).is_empty());
        // A word search, in either mode and with a phrase, keeps a gate:
        // its lookup is an `OR` of conjunctions, never an `AND` over an `OR`.
        for (query, mode) in [
            ("alice", "or"),
            ("alice smith", "and"),
            (r#"lee "a b""#, "or"),
        ] {
            let search = text_match(name_of(DOC), query, mode);
            assert!(
                !json_prune_leaves(slice::from_ref(&search), &fts, &resolve).is_empty(),
                "{query} {mode}"
            );
        }
    }

    #[test]
    fn not_null_is_a_string_at_the_path() {
        let PrefixLookup::Prefix(head) = string_prefix(&name_path(), "") else {
            panic!("no prefix walks the dictionary");
        };
        assert_eq!(
            exact(&name_of(DOC).is_not_null()),
            Some(doc_leaf(head, LeafKind::JsonPrefix))
        );
        assert_eq!(
            lower(&name_of(DOC).is_not_null()),
            Some(any(&[exists_term(&name_path())]))
        );
    }

    /// A table holding a file analyzed before positioned paths and one
    /// after. A positioned lookup on the older file reads its `[]` terms and
    /// checks those rows against their text, so the table answers as the
    /// text does, before a re-analysis repairs that file and after.
    #[test]
    fn a_file_without_positioned_paths_reads_them_as_any_element() {
        use std::{ops::Range, sync::atomic::Ordering};

        use arrow_array::{Int64Array, LargeStringArray, RecordBatch};
        use arrow_schema::{DataType, Field, Schema};
        use tempfile::TempDir;

        use crate::{
            ReindexOptions,
            storage::{LocalFsStorageProvider, StorageProvider},
            superfile::{builder::FtsConfig, fts::analysis::Analyzer},
            supertable::{Supertable, SupertableOptions},
        };

        /// Rows of each file.
        const ROWS: i64 = 40;
        let schema = Arc::new(Schema::new(vec![
            Field::new("n", DataType::Int64, false),
            Field::new(DOC, DataType::LargeUtf8, true),
            Field::new("raw", DataType::LargeUtf8, true),
        ]));
        let dir = TempDir::new().expect("tempdir");
        let storage: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let options = SupertableOptions::new(
            Arc::clone(&schema),
            vec![FtsConfig::new(DOC).analyzer(Analyzer::JsonPath)],
            vec![],
        )
        .expect("options")
        .with_storage(storage);
        let table = Supertable::create(options).expect("create");
        let document = |n: i64| match n % 5 {
            0 => format!(r#"{{"items":[{{"sku":"a{}"}},{{"sku":"b"}}]}}"#, n % 3),
            // The first element lacks the key a later one holds.
            1 => r#"{"items":[{"qty":1},{"sku":"a1"}],"tags":["blue","red"]}"#.to_owned(),
            2 => r#"{"items":[],"m":[["a"],["b"]]}"#.to_owned(),
            3 => r#"{"tags":["red","blue"],"items":{"0":{"sku":"a0"}}}"#.to_owned(),
            _ => r#"{"m":[["b"],["a"]],"items":[{"sku":"b"}]}"#.to_owned(),
        };
        let append = |rows: Range<i64>| {
            let docs: Vec<String> = rows.clone().map(document).collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(rows)),
                    Arc::new(LargeStringArray::from_iter_values(docs.iter())),
                    Arc::new(LargeStringArray::from_iter_values(docs.iter())),
                ],
            )
            .expect("batch");
            let mut writer = table.writer().expect("writer");
            writer.append(&batch).expect("append");
            writer.commit().expect("commit");
        };
        let positions = &table.options().writes_json_path_without_positions;
        positions.store(true, Ordering::Relaxed);
        append(0..ROWS);
        positions.store(false, Ordering::Relaxed);
        append(ROWS..2 * ROWS);
        let stale = table
            .index_staleness(&ReindexOptions::default())
            .expect("assess");
        assert_eq!(
            (stale.superfiles, stale.awaiting_reanalysis),
            (2, 1),
            "one file of each analysis: {stale:?}"
        );

        let predicates = [
            "json_contains({c}, 'items', 0, 'sku')",
            "NOT json_contains({c}, 'items', 0, 'sku')",
            "json_contains({c}, 'm', 0, 0)",
            "json_get_str({c}, 'items', 0, 'sku') = 'a1'",
            "json_get_str({c}, 'items', 0, 'sku') IN ('a0', 'b')",
            "json_get_str({c}, 'items', 0, 'sku') LIKE 'a%'",
            "json_get_str({c}, 'items', 0, 'sku') IS NOT NULL",
            "json_get_str({c}, 'tags', 0) = 'red'",
            "json_get_str({c}, 'm', 0, 0) = 'b'",
        ];
        let rows = |sql: &str| -> Vec<i64> {
            let batches = table
                .reader()
                .expect("reader")
                .query_sql(sql)
                .unwrap_or_else(|e| panic!("{sql}: {e}"));
            batches
                .iter()
                .flat_map(|b| {
                    let n = b
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .expect("an Int64 column");
                    n.values().to_vec()
                })
                .collect()
        };
        let check = |stage: &str| {
            for predicate in predicates {
                let on = |column: &str| predicate.replace("{c}", column);
                let want = rows(&format!(
                    "SELECT n FROM supertable WHERE {} ORDER BY n",
                    on("raw")
                ));
                // Each predicate holds on rows of both files, so a lookup
                // that found nothing in the older one would be caught.
                assert!(
                    want.iter().any(|&n| n < ROWS) && want.iter().any(|&n| n >= ROWS),
                    "{predicate}: {want:?}"
                );
                let got = rows(&format!(
                    "SELECT n FROM supertable WHERE {} ORDER BY n",
                    on(DOC)
                ));
                assert_eq!(got, want, "{stage}: {predicate}");
                let count = rows(&format!(
                    "SELECT count(*) FROM supertable WHERE {}",
                    on(DOC)
                ));
                assert_eq!(
                    count,
                    vec![want.len() as i64],
                    "{stage}: count of {predicate}"
                );
            }
        };
        check("mixed");
        table
            .reindex(&ReindexOptions::reanalyzing())
            .expect("re-analyze");
        assert!(
            table
                .index_staleness(&ReindexOptions::default())
                .expect("assess")
                .is_current(),
            "the older file is re-analyzed"
        );
        check("repaired");
    }
}
