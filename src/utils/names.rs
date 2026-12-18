// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Where each of a list of column names sits in another list, found in one pass.
//!
//! Looking names up one at a time scans the other list per name, so finding every column of a
//! table that way grows with the square of its width. Matching them all at once costs one walk.

use rustc_hash::FxHashMap;

/// Where each name of one list sits in another: [`positions_by_name`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Positions {
    /// The two lists are the same names in the same order: name `i` is at `i`. Holds nothing,
    /// which is what a batch in its table's order costs.
    InOrder(usize),
    /// Per name, where it is, `None` where it is absent.
    Mapped(Vec<Option<u32>>),
}

impl Positions {
    /// The position of the `at`th wanted name.
    pub(crate) fn get(&self, at: usize) -> Option<usize> {
        match self {
            Self::InOrder(_) => Some(at),
            Self::Mapped(at_of) => at_of[at].map(|i| i as usize),
        }
    }

    /// The position of each wanted name, in order.
    pub(crate) fn iter(&self) -> impl ExactSizeIterator<Item = Option<usize>> + Clone + '_ {
        let len = match self {
            Self::InOrder(len) => *len,
            Self::Mapped(at_of) => at_of.len(),
        };
        (0..len).map(|at| self.get(at))
    }

    /// Whether every wanted name was found.
    pub(crate) fn all_found(&self) -> bool {
        match self {
            Self::InOrder(_) => true,
            Self::Mapped(at_of) => at_of.iter().all(Option::is_some),
        }
    }
}

/// Where each name in `wanted` sits in `have`, `None` where `have` lacks it: the first of a name,
/// as [`arrow_schema::Schema::index_of`] finds it. A batch mostly carries a table's columns in the
/// table's own order, which costs one compare per column and holds nothing. Otherwise the wanted
/// names are indexed and `have` is walked once, so a query asking for three columns of a wide
/// table holds three entries, not one per column of the table.
///
/// When `have` is `wanted` exactly, name `i` is at `i` even if a name repeats, where a scan would
/// find the first: callers pass schemas, which never name a column twice.
pub(crate) fn positions_by_name<'a, 'b>(
    wanted: impl ExactSizeIterator<Item = &'a str> + Clone,
    have: impl ExactSizeIterator<Item = &'b str> + Clone,
) -> Positions {
    if wanted.len() == have.len() && wanted.clone().eq(have.clone()) {
        return Positions::InOrder(wanted.len());
    }
    // Positions are kept as u32: no schema reaches 4 billion columns.
    debug_assert!(u32::try_from(have.len()).is_ok());
    let mut slot: FxHashMap<&str, usize> = FxHashMap::default();
    slot.reserve(wanted.len());
    for (i, name) in wanted.clone().enumerate() {
        slot.entry(name).or_insert(i);
    }
    let mut at_of = vec![None; wanted.len()];
    let mut missing = slot.len();
    for (j, name) in (0u32..).zip(have) {
        if missing == 0 {
            break;
        }
        if let Some(&i) = slot.get(name)
            && at_of[i].is_none()
        {
            at_of[i] = Some(j);
            missing -= 1;
        }
    }
    // A name wanted twice is where its first mention found it.
    if slot.len() < at_of.len() {
        for (i, name) in wanted.enumerate() {
            let first = slot[name];
            if first != i {
                at_of[i] = at_of[first];
            }
        }
    }
    Positions::Mapped(at_of)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every shape one list of names takes against another (in order, reordered, some missing,
    /// some extra, a name twice on either side, a few of many, none): each name is found where a
    /// scan finds it first.
    #[test]
    fn positions_by_name_finds_each_name_where_a_scan_finds_it_first() {
        let table = ["a", "b", "c", "d"];
        let cases: [(&[&str], Vec<&str>); 9] = [
            (&table, vec!["a", "b", "c", "d"]),
            (&table, vec!["d", "c", "b", "a"]),
            (&table, vec!["b", "d"]),
            (&table, vec!["x", "a", "b", "c", "d", "y"]),
            (&table, vec!["a", "c", "a", "d", "b"]),
            (&table, vec![]),
            (&["c", "a", "c"], vec!["a", "b", "c", "d"]),
            (&["d", "x"], vec!["a", "b", "c", "d"]),
            (&[], vec!["a", "b"]),
        ];
        for (wanted, have) in cases {
            let scan: Vec<Option<usize>> = wanted
                .iter()
                .map(|name| have.iter().position(|h| h == name))
                .collect();
            let positions = positions_by_name(wanted.iter().copied(), have.iter().copied());
            assert_eq!(
                positions.iter().collect::<Vec<_>>(),
                scan,
                "{wanted:?} in {have:?}"
            );
            assert_eq!(
                positions.all_found(),
                scan.iter().all(Option::is_some),
                "{wanted:?} in {have:?}"
            );
        }
        // A batch in the table's order holds no positions.
        assert_eq!(
            positions_by_name(table.iter().copied(), table.iter().copied()),
            Positions::InOrder(table.len())
        );
    }

    /// A few names looked up in a wide list hold one entry per name asked for.
    #[test]
    fn a_narrow_lookup_holds_only_what_it_asks_for() {
        let wide: Vec<String> = (0..25_000).map(|i| format!("c{i:05}")).collect();
        let positions = positions_by_name(
            ["c24999", "c00007", "absent"].into_iter(),
            wide.iter().map(String::as_str),
        );
        assert_eq!(
            positions,
            Positions::Mapped(vec![Some(24_999), Some(7), None])
        );
    }
}
