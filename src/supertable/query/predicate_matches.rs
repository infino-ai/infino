// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The rows a `WHERE` matched in a row group, kept across statements.
//!
//! A statement repeated over kept decoded columns checks its `WHERE` on every
//! row again: `body LIKE '%error%'` scans the text of every row, every time,
//! though a superfile's rows never change. The scan of kept columns
//! ([`CachedScanExec`]) keeps, per row group, which rows a `WHERE` matched,
//! and a later statement with the same `WHERE` takes them from here: it skips
//! a row group no row of which matched without reading its columns, and
//! hands on just the matching rows of the others without checking any.
//!
//! What is kept is which rows of the file match, never an answer: deleted
//! rows are left out after, as on every read, so a delete needs nothing
//! dropped; a superfile never changes, so an entry holds for as long as its
//! file does, and a compaction's new files start with none.
//!
//! Only a `WHERE` that gives the same rows on every run, and whose
//! expression says all that decides them, is kept: one built of columns,
//! literals and the plain operators ([`predicate_key`]). A filter whose value comes
//! from the statement as it runs (a join's or a top-k's tightening bound, a
//! subquery's result) or any function call is checked as before. Two
//! `WHERE`s share entries only when they are the same expression, literals
//! and types included; the columns are named rather than placed, so the
//! same `WHERE` under another projection finds them.
//!
//! [`CachedScanExec`]: super::exec::cached_scan_exec::CachedScanExec

use std::{
    hash::{Hash, Hasher},
    sync::Arc,
};

use datafusion::{
    arrow::{
        array::{Array, ArrayRef, BooleanArray},
        buffer::BooleanBuffer,
        compute::filter,
    },
    common::{
        ScalarValue,
        tree_node::{Transformed, TreeNode, TreeNodeRecursion},
    },
    functions_aggregate::min_max::{MaxAccumulator, MinAccumulator},
    logical_expr::Accumulator,
    physical_expr::{
        PhysicalExpr,
        expressions::{
            BinaryExpr, CaseExpr, CastExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr,
            LikeExpr, Literal, NegativeExpr, NotExpr, TryCastExpr,
        },
    },
};

use crate::supertable::manifest::SuperfileUri;

/// Matched rows are handed on alone, without the others, only when they are
/// at most this fraction of the row group: cutting every column down to more
/// copies about as many rows as the filter above copies again.
const SELECTS_SHARE_DIVISOR: usize = 4;

/// Bytes an entry takes beside its rows: its key and the list's own, for a
/// `WHERE` of a few nodes. A larger `WHERE` (a long `IN` list) is charged
/// its own bytes instead.
const ENTRY_OVERHEAD_BYTES: usize = 128;

/// Bytes charged for each node of a keyed `WHERE`, beside its literals' own.
const KEY_NODE_BYTES: usize = 16;

/// A `WHERE` as a key among kept matches: the expression itself, compared and
/// hashed by its nodes, literals and types, with its columns named rather
/// than placed ([`predicate_key`]). Two `WHERE`s that print alike but differ
/// in a value (`make_array('a, b')` and `make_array('a', 'b')`) are other
/// keys.
#[derive(Debug, Clone)]
pub(crate) struct PredicateKey {
    expr: Arc<dyn PhysicalExpr>,
    /// About the bytes the expression holds: its literals and nodes.
    bytes: usize,
}

impl PredicateKey {
    /// About the bytes the key holds, charged to every entry it keys.
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

impl PartialEq for PredicateKey {
    fn eq(&self, other: &Self) -> bool {
        self.expr.as_ref() == other.expr.as_ref()
    }
}

impl Eq for PredicateKey {}

impl Hash for PredicateKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.expr.as_ref().hash(state);
    }
}

/// One row group of one superfile, under one schema generation, and a
/// `WHERE` over its columns ([`predicate_key`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct MatchKey {
    pub(crate) uri: SuperfileUri,
    pub(crate) schema_id: u32,
    pub(crate) row_group: usize,
    pub(crate) predicate: PredicateKey,
}

/// Which rows of a row group a `WHERE` matched, deleted ones included.
#[derive(Debug, Clone)]
pub(crate) enum Matches {
    /// No row.
    None,
    /// Every row.
    All,
    /// The rows set in the buffer, one bit per row of the row group.
    Some(BooleanBuffer),
}

impl Matches {
    /// The rows `mask` sets, one per row of the row group. A null is no match.
    pub(crate) fn from_mask(mask: &BooleanArray) -> Self {
        let rows = match mask.nulls() {
            Some(present) => mask.values() & present.inner(),
            None => mask.values().clone(),
        };
        match rows.count_set_bits() {
            0 => Self::None,
            n if n == rows.len() => Self::All,
            _ => Self::Some(rows),
        }
    }

    /// Whether the matched rows are few enough to hand on alone: no row, or
    /// at most a [`SELECTS_SHARE_DIVISOR`]th of the row group's.
    pub(crate) fn selects(&self) -> bool {
        match self {
            Self::None => true,
            Self::All => false,
            Self::Some(rows) => rows.count_set_bits() * SELECTS_SHARE_DIVISOR <= rows.len(),
        }
    }

    /// About the bytes the entry keeps under `key`.
    pub(crate) fn bytes(&self, key: &MatchKey) -> usize {
        ENTRY_OVERHEAD_BYTES.max(key.predicate.bytes())
            + match self {
                Self::None | Self::All => 0,
                Self::Some(rows) => rows.inner().len(),
            }
    }

    /// The rows of the row group's `rows` rows that `live` keeps (every row
    /// without it) and the `WHERE` matched; `None` when that is every row.
    pub(crate) fn kept(&self, live: Option<BooleanArray>, rows: usize) -> Option<BooleanArray> {
        match (self, live) {
            (Self::All, live) => live,
            (Self::None, _) => Some(BooleanArray::new(BooleanBuffer::new_unset(rows), None)),
            (Self::Some(matched), None) => Some(BooleanArray::new(matched.clone(), None)),
            (Self::Some(matched), Some(live)) => {
                Some(BooleanArray::new(matched & live.values(), None))
            }
        }
    }
}

/// One column's bounds over the rows a `WHERE` matched in a row group,
/// deleted ones included, so they hold however many are deleted later.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct BoundsKey {
    pub(crate) matches: MatchKey,
    pub(crate) column: String,
}

/// The lowest and highest value of a column among the rows a `WHERE`
/// matched in a row group, as the scan types the column, and how many of
/// those rows hold none. A row group's own statistics cover every row: for a
/// `WHERE` that leaves out its most common value (`s <> ''`), these are the
/// bounds a top-k on the column can rule the row group out by.
#[derive(Debug, Clone)]
pub(crate) struct MatchedBounds {
    pub(crate) min: ScalarValue,
    pub(crate) max: ScalarValue,
    pub(crate) nulls: u64,
    pub(crate) rows: u64,
}

impl MatchedBounds {
    /// `column`'s bounds over the rows `matched` sets of its row group;
    /// `None` when no row matched or the bounds can't be taken.
    pub(crate) fn of(column: &ArrayRef, matched: &Matches) -> Option<Self> {
        let column = match matched {
            Matches::None => return None,
            Matches::All => Arc::clone(column),
            Matches::Some(rows) => {
                filter(column.as_ref(), &BooleanArray::new(rows.clone(), None)).ok()?
            }
        };
        let fold = |accumulator: &mut dyn Accumulator| {
            accumulator.update_batch(&[Arc::clone(&column)]).ok()?;
            accumulator.evaluate().ok()
        };
        let data_type = column.data_type();
        let min = fold(&mut MinAccumulator::try_new(data_type).ok()?)?;
        let max = fold(&mut MaxAccumulator::try_new(data_type).ok()?)?;
        Some(Self {
            min,
            max,
            nulls: column.null_count() as u64,
            rows: column.len() as u64,
        })
    }

    /// About the bytes the entry keeps under `key`.
    pub(crate) fn bytes(&self, key: &BoundsKey) -> usize {
        ENTRY_OVERHEAD_BYTES.max(key.matches.predicate.bytes())
            + key.column.len()
            + self.min.size()
            + self.max.size()
    }
}

/// `predicate`'s key, when the rows it matches depend only on the row's
/// values: `None` for one any node of which isn't a column, a literal or a
/// plain operator (comparisons, `LIKE`, `IN`, `IS NULL`, `CASE`, casts).
/// A function call gets none, however stable: a function compares by its
/// name and arguments, not by what it carries (a text match's analyzer, a
/// fuzzy word's expansion over the table's other files), so two calls that
/// match different rows could share a key. Columns are keyed by name, not by
/// their place in the scan.
pub(crate) fn predicate_key(predicate: &Arc<dyn PhysicalExpr>) -> Option<PredicateKey> {
    let mut stable = true;
    let mut bytes = 0;
    predicate
        .apply(|node| {
            bytes += KEY_NODE_BYTES
                + node
                    .downcast_ref::<Literal>()
                    .map_or(0, |literal| literal.value().size());
            let plain = node.downcast_ref::<Column>().is_some()
                || node.downcast_ref::<Literal>().is_some()
                || node.downcast_ref::<BinaryExpr>().is_some()
                || node.downcast_ref::<LikeExpr>().is_some()
                || node.downcast_ref::<NotExpr>().is_some()
                || node.downcast_ref::<IsNullExpr>().is_some()
                || node.downcast_ref::<IsNotNullExpr>().is_some()
                || node.downcast_ref::<InListExpr>().is_some()
                || node.downcast_ref::<CastExpr>().is_some()
                || node.downcast_ref::<TryCastExpr>().is_some()
                || node.downcast_ref::<NegativeExpr>().is_some()
                || node.downcast_ref::<CaseExpr>().is_some();
            stable &= plain;
            Ok(match plain {
                true => TreeNodeRecursion::Continue,
                false => TreeNodeRecursion::Stop,
            })
        })
        .ok()?;
    if !stable {
        return None;
    }
    let named = Arc::clone(predicate)
        .transform(|node| {
            Ok(match node.downcast_ref::<Column>() {
                Some(column) => Transformed::yes(
                    Arc::new(Column::new(column.name(), 0)) as Arc<dyn PhysicalExpr>
                ),
                None => Transformed::no(node),
            })
        })
        .ok()?
        .data;
    Some(PredicateKey { expr: named, bytes })
}

#[cfg(test)]
mod tests {
    use datafusion::{
        arrow::datatypes::{DataType, Field, Schema},
        common::{ScalarValue, config::ConfigOptions},
        functions::string,
        logical_expr::Operator,
        physical_expr::{
            ScalarFunctionExpr,
            expressions::{binary, col, in_list, lit},
        },
    };

    use datafusion::arrow::{
        array::{ListArray, StringArray},
        buffer::OffsetBuffer,
    };

    use super::*;

    /// Values in the long `IN` list.
    const IN_LIST_VALUES: usize = 1_000;

    /// Bytes each of them holds at least, as a string literal.
    const IN_LIST_VALUE_BYTES: usize = 16;

    /// `name` compared with `value` by `op`, over a scan of `columns`.
    fn compare(
        columns: &[&str],
        name: &str,
        op: Operator,
        value: ScalarValue,
    ) -> Arc<dyn PhysicalExpr> {
        let schema = Schema::new(
            columns
                .iter()
                .map(|c| Field::new(*c, DataType::Int64, true))
                .collect::<Vec<_>>(),
        );
        binary(col(name, &schema).expect("column"), op, lit(value), &schema).expect("comparison")
    }

    #[test]
    fn the_same_where_under_another_projection_has_the_same_key() {
        let alone = compare(&["b"], "b", Operator::Eq, ScalarValue::Int64(Some(5)));
        let beside = compare(&["a", "b"], "b", Operator::Eq, ScalarValue::Int64(Some(5)));
        assert_eq!(predicate_key(&alone), predicate_key(&beside));
        assert!(predicate_key(&alone).is_some());
    }

    #[test]
    fn a_where_differing_in_a_literal_or_its_type_has_another_key() {
        let five = compare(&["b"], "b", Operator::Eq, ScalarValue::Int64(Some(5)));
        let six = compare(&["b"], "b", Operator::Eq, ScalarValue::Int64(Some(6)));
        let other_op = compare(&["b"], "b", Operator::NotEq, ScalarValue::Int64(Some(5)));
        let keys = [&five, &six, &other_op].map(predicate_key);
        assert_ne!(keys[0], keys[1]);
        assert_ne!(keys[0], keys[2]);
    }

    #[test]
    fn lists_that_print_alike_have_other_keys() {
        let item = Arc::new(Field::new_list_field(DataType::Utf8, true));
        let list = |values: &[&str]| {
            ScalarValue::List(Arc::new(ListArray::new(
                Arc::clone(&item),
                OffsetBuffer::from_lengths([values.len()]),
                Arc::new(StringArray::from(values.to_vec())),
                None,
            )))
        };
        let schema = Schema::new(vec![Field::new("tags", DataType::List(item.clone()), true)]);
        let equals = |value: ScalarValue| {
            binary(
                col("tags", &schema).expect("column"),
                Operator::Eq,
                lit(value),
                &schema,
            )
            .expect("tags = [..]")
        };
        let one = equals(list(&["a, b"]));
        let two = equals(list(&["a", "b"]));
        assert_eq!(format!("{one}"), format!("{two}"), "the two print alike");
        assert_ne!(predicate_key(&one), predicate_key(&two));
    }

    #[test]
    fn a_long_in_list_is_charged_for_its_values() {
        let schema = Schema::new(vec![Field::new("s", DataType::Utf8, true)]);
        let values = (0..IN_LIST_VALUES)
            .map(|n| lit(ScalarValue::Utf8(Some(format!("value number {n}")))))
            .collect::<Vec<_>>();
        let predicate = in_list(col("s", &schema).expect("column"), values, &false, &schema)
            .expect("s IN (..)");
        let key = predicate_key(&predicate).expect("a key");
        assert!(key.bytes() > IN_LIST_VALUES * IN_LIST_VALUE_BYTES);
    }

    #[test]
    fn a_where_calling_a_function_has_no_key() {
        let schema = Schema::new(vec![Field::new("s", DataType::Utf8, true)]);
        let upper = ScalarFunctionExpr::try_new(
            string::upper(),
            vec![col("s", &schema).expect("column")],
            &schema,
            Arc::new(ConfigOptions::default()),
        )
        .expect("upper(s)");
        let predicate = binary(
            Arc::new(upper),
            Operator::Eq,
            lit(ScalarValue::Utf8(Some("X".to_owned()))),
            &schema,
        )
        .expect("upper(s) = 'X'");
        assert_eq!(predicate_key(&predicate), None);
    }

    #[test]
    fn matches_leave_out_deleted_rows_and_nulls() {
        let matched = Matches::from_mask(&BooleanArray::from(vec![
            Some(true),
            None,
            Some(true),
            Some(false),
        ]));
        let live = BooleanArray::from(vec![true, true, false, true]);
        let kept = matched.kept(Some(live), 4).expect("a mask");
        assert_eq!(kept, BooleanArray::from(vec![true, false, false, false]));
        assert!(matches!(
            Matches::from_mask(&BooleanArray::from(vec![false, false])),
            Matches::None
        ));
        assert!(matches!(
            Matches::from_mask(&BooleanArray::from(vec![true, true])),
            Matches::All
        ));
        // Few matches are handed on alone; most of a row group is not.
        let one_in_four = Matches::from_mask(&BooleanArray::from(vec![true, false, false, false]));
        assert!(one_in_four.selects());
        let half = Matches::from_mask(&BooleanArray::from(vec![true, true, false, false]));
        assert!(!half.selects());
        assert!(!Matches::All.selects());
    }
}
