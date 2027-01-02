// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A column's table-wide value counts, carried from one snapshot of a table
//! to the next.
//!
//! The counts of a table are the sum of its superfiles' own. Summed afresh
//! on every snapshot they cost time in proportion to the table, paid by the
//! first statement after each commit. An append only adds superfiles and a
//! compaction swaps a few for one, so the sum the last snapshot reached is
//! kept, and a new snapshot adds the superfiles that came and takes off the
//! ones that went. The counts are exact, so taking a superfile's counts off
//! leaves exactly the sum of the rest.

use std::{
    collections::HashMap,
    mem,
    sync::{Arc, Mutex, PoisonError},
};

use arrow_schema::DataType;
use datafusion::common::ScalarValue;
use tokio::{
    runtime::{Handle, RuntimeFlavor},
    task::block_in_place,
};
use uuid::Uuid;

use crate::supertable::{
    manifest::{SectionWalkHold, SuperfileEntry, list::ScalarValueCounts},
    query::skip::file_lacks_column,
    schema::FieldId,
};

/// The most distinct values a column's table-wide counts hold. Past it the
/// statistics hold no exact answer for the table, and the grouped count runs
/// instead, giving the same rows. It bounds what the carry keeps for a column
/// and what one answer from the statistics returns. It is its own setting:
/// what one superfile keeps is bounded by bytes, by
/// [`VALUE_TABLES_BUDGET_BYTES`](crate::supertable::manifest::list::VALUE_TABLES_BUDGET_BYTES).
pub(crate) const MAX_TABLE_VALUE_COUNTS: usize = 1024;

/// The carried sums of one table, one per column asked for. Shared by every
/// reader of the table, whatever snapshot each pins: a reader on an older
/// snapshot takes the newer superfiles back off.
#[derive(Debug, Default)]
pub(crate) struct ValueCountCarry {
    columns: Mutex<HashMap<FieldId, CarriedColumn>>,
    /// One sum at a time per column, held across its reads: statements that
    /// ask together for a column read its lacking files once, not once each.
    /// Apart from `columns`, so a sum of another column does not wait.
    summing: Mutex<HashMap<FieldId, Arc<Mutex<()>>>>,
}

/// One column's sum and the superfiles it covers.
#[derive(Debug)]
struct CarriedColumn {
    /// The type the values were counted in. A column the table now reads as
    /// another type starts over.
    data_type: DataType,
    /// The superfiles the sum covers, each with what it added to the sum,
    /// so it can be taken off again when the superfile leaves. The counts
    /// are kept rather than the superfile's entry: an entry reads its
    /// statistics from its part's summaries section, which covers every
    /// superfile of the part as that commit wrote it, so holding the entry
    /// first seen for each superfile would keep one superseded section alive
    /// per commit the table took between reads.
    files: HashMap<Uuid, FileCounts>,
    sum: Sum,
}

#[derive(Debug)]
enum Sum {
    /// Each value's count across the superfiles, at most
    /// [`MAX_TABLE_VALUE_COUNTS`] values.
    Counts(HashMap<ScalarValue, u64>),
    /// The same as [`CarriedColumn::counts`] hands it out, until a superfile
    /// joins or leaves: every statement that filters by the column asks for it.
    Listed(ScalarValueCounts),
    /// No exact answer: the values ran past the limit, or a superfile holding
    /// values recorded no counts. More superfiles keep it so; one leaving
    /// starts the sum over, since nothing can be taken off an unknown sum.
    Unknown,
}

impl Sum {
    /// The sum to change, `None` when it is unknown.
    fn counts(&mut self) -> Option<&mut HashMap<ScalarValue, u64>> {
        if let Sum::Listed(listed) = self {
            *self = Sum::Counts(listed.entries().iter().cloned().collect());
        }
        match self {
            Sum::Counts(sum) => Some(sum),
            _ => None,
        }
    }

    /// Adds a superfile's `counts`; an unknown sum stays so.
    fn add(&mut self, counts: &FileCounts) {
        let Some(sum) = self.counts() else {
            return;
        };
        let known = match counts {
            FileCounts::NoValues => true,
            FileCounts::Unrecorded => false,
            FileCounts::Values(counts) => {
                counts.entries().iter().all(|(value, count)| {
                    let total = sum.entry(value.clone()).or_default();
                    match total.checked_add(*count) {
                        Some(added) => {
                            *total = added;
                            true
                        }
                        None => false,
                    }
                }) && sum.len() <= MAX_TABLE_VALUE_COUNTS
            }
        };
        if !known {
            *self = Sum::Unknown;
        }
    }
}

/// What one superfile adds to a column's sum.
#[derive(Debug, Clone)]
enum FileCounts {
    Values(ScalarValueCounts),
    /// The column holds only nulls there: nothing to count.
    NoValues,
    /// The superfile holds values but recorded no counts of them.
    Unrecorded,
}

/// What `entry` adds to column `column`'s sum.
fn file_counts(entry: &SuperfileEntry, column: FieldId) -> FileCounts {
    let Some(stats) = entry.scalar_stats.column(column) else {
        // A file without the column holds it null in every row.
        return match file_lacks_column(entry, column) {
            true => FileCounts::NoValues,
            false => FileCounts::Unrecorded,
        };
    };
    match stats.value_counts() {
        Some(counts) => FileCounts::Values(counts),
        None if stats.all_null() => FileCounts::NoValues,
        None => FileCounts::Unrecorded,
    }
}

/// `total`, a column's counts over a set of superfiles, without the counts
/// `files` among them recorded: the counts of the rest of the set. `None`
/// when one of `files` holds values it recorded no counts of, or recorded
/// more of a value than `total` holds, which a sum over a set holding it
/// never does. A value whose count reaches zero is left out.
pub(crate) fn counts_without(
    total: &ScalarValueCounts,
    files: &[Arc<SuperfileEntry>],
    column: FieldId,
) -> Option<HashMap<ScalarValue, u64>> {
    let mut left: HashMap<ScalarValue, u64> = total.entries().iter().cloned().collect();
    // A part's statistics groups at a time (see `SectionWalkHold`).
    let mut walk = SectionWalkHold::default();
    for entry in files {
        walk.enter(entry, &[column]);
        match file_counts(entry, column) {
            FileCounts::NoValues => {}
            FileCounts::Unrecorded => return None,
            FileCounts::Values(counts) => {
                left = take_off(left, counts.entries().iter().map(|(v, n)| (v, *n)))?;
            }
        }
    }
    Some(left)
}

/// `counts` with each of `less` taken off, a value reaching zero left out;
/// `None` when one takes off more than `counts` holds.
pub(crate) fn take_off<'a>(
    mut counts: HashMap<ScalarValue, u64>,
    less: impl Iterator<Item = (&'a ScalarValue, u64)>,
) -> Option<HashMap<ScalarValue, u64>> {
    for (value, count) in less {
        let held = counts.get_mut(value)?;
        *held = held.checked_sub(count)?;
        if *held == 0 {
            counts.remove(value);
        }
    }
    Some(counts)
}

/// Column `column`'s counts over `files`, added up. `None` when one of them
/// holds values it recorded no counts of, or they hold more than
/// [`MAX_TABLE_VALUE_COUNTS`] distinct values together.
pub(crate) fn counts_of(
    files: &[Arc<SuperfileEntry>],
    column: FieldId,
) -> Option<HashMap<ScalarValue, u64>> {
    let mut sum = Sum::Counts(HashMap::new());
    // A part's statistics groups at a time (see `SectionWalkHold`).
    let mut walk = SectionWalkHold::default();
    for entry in files {
        walk.enter(entry, &[column]);
        sum.add(&file_counts(entry, column));
        // An unknown sum stays unknown, so the superfiles after it are not read.
        if matches!(sum, Sum::Unknown) {
            return None;
        }
    }
    match sum {
        Sum::Counts(counts) => Some(counts),
        _ => None,
    }
}

impl ValueCountCarry {
    /// Column `column`'s exact value counts over `files`, read as
    /// `data_type`: the carried sum brought to `files` by adding the
    /// superfiles it lacks and taking off the ones `files` lacks. A
    /// superfile whose column holds only nulls adds nothing, so a column
    /// with no value at all has empty counts. `None` when there is no exact
    /// answer: more than [`MAX_TABLE_VALUE_COUNTS`] values, or a superfile
    /// holding values that recorded no counts.
    pub(crate) fn sum(
        &self,
        column: FieldId,
        data_type: &DataType,
        files: &[Arc<SuperfileEntry>],
    ) -> Option<ScalarValueCounts> {
        let summing = Arc::clone(
            self.summing
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(column)
                .or_default(),
        );
        // Waiting blocks: on a runtime worker, the runtime is told, so the
        // holder's reads, which need the workers, still finish.
        let _summing = match Handle::try_current() {
            Ok(handle) if matches!(handle.runtime_flavor(), RuntimeFlavor::MultiThread) => {
                block_in_place(|| summing.lock().unwrap_or_else(PoisonError::into_inner))
            }
            _ => summing.lock().unwrap_or_else(PoisonError::into_inner),
        };
        // The files the carry lacks are read before it is locked, a part's
        // statistics groups at a time (see `SectionWalkHold`): reading a
        // group may block, and other statements wait on the lock. None is
        // read once the sum is unknown, which a file without counts makes it
        // and which only starts over when a file it counted is gone.
        let lacking: Vec<&Arc<SuperfileEntry>> = {
            let columns = self
                .columns
                .lock()
                .expect("value-count carry lock poisoned");
            match columns.get(&column) {
                Some(carried) if carried.data_type == *data_type => {
                    let stays_unknown = matches!(carried.sum, Sum::Unknown)
                        && carried.files.len()
                            == files
                                .iter()
                                .filter(|entry| carried.files.contains_key(&entry.superfile_id))
                                .count();
                    if stays_unknown {
                        Vec::new()
                    } else if matches!(carried.sum, Sum::Unknown) {
                        // A file it counted is gone, so it starts over
                        // under the lock: every file is read here instead.
                        files.iter().collect()
                    } else {
                        files
                            .iter()
                            .filter(|entry| !carried.files.contains_key(&entry.superfile_id))
                            .collect()
                    }
                }
                _ => files.iter().collect(),
            }
        };
        let mut read: HashMap<Uuid, FileCounts> = HashMap::new();
        // The sum of what is read here alone: once it is unknown, so is the
        // carry's with these files in it, which then reads no more of them.
        let mut ahead = Sum::Counts(HashMap::new());
        let mut walk = SectionWalkHold::default();
        for entry in lacking {
            walk.enter(entry, &[column]);
            let counts = file_counts(entry, column);
            // A group that could not be read gives no counts, which the
            // carry would keep as none recorded: read it again next time.
            if entry.scalar_stats.column_unavailable(column) {
                return None;
            }
            ahead.add(&counts);
            read.insert(entry.superfile_id, counts);
            if matches!(ahead, Sum::Unknown) {
                break;
            }
        }
        drop(walk);
        let mut columns = self
            .columns
            .lock()
            .expect("value-count carry lock poisoned");
        let carried = columns
            .entry(column)
            .or_insert_with(|| CarriedColumn::empty(data_type));
        if carried.data_type != *data_type {
            *carried = CarriedColumn::empty(data_type);
        }
        let current: HashMap<Uuid, &Arc<SuperfileEntry>> = files
            .iter()
            .map(|entry| (entry.superfile_id, entry))
            .collect();
        let gone: Vec<Uuid> = carried
            .files
            .keys()
            .filter(|suid| !current.contains_key(suid))
            .copied()
            .collect();
        if !gone.is_empty() && !carried.take_off(&gone) {
            *carried = CarriedColumn::empty(data_type);
        }
        // A file read above, else one another statement took off the carry
        // meanwhile, read here a part's groups at a time too.
        let mut walk = SectionWalkHold::default();
        for entry in files {
            if !carried.files.contains_key(&entry.superfile_id) {
                let counts = match read.remove(&entry.superfile_id) {
                    Some(counts) => counts,
                    // An unknown sum takes no counts (see `CarriedColumn::add`).
                    None if matches!(carried.sum, Sum::Unknown) => FileCounts::Unrecorded,
                    None => {
                        walk.enter(entry, &[column]);
                        let counts = file_counts(entry, column);
                        // Unreadable, as above: the carry starts over rather
                        // than keep that.
                        if entry.scalar_stats.column_unavailable(column) {
                            *carried = CarriedColumn::empty(data_type);
                            return None;
                        }
                        counts
                    }
                };
                carried.add(entry.superfile_id, counts);
            }
        }
        carried.counts()
    }
}

impl CarriedColumn {
    /// A sum over no superfiles.
    fn empty(data_type: &DataType) -> Self {
        Self {
            data_type: data_type.clone(),
            files: HashMap::new(),
            sum: Sum::Counts(HashMap::new()),
        }
    }

    /// Adds `superfile`'s `counts`.
    fn add(&mut self, superfile: Uuid, counts: FileCounts) {
        // An unknown sum is never taken from, only started over: keep the
        // superfile's id, not its decoded counts.
        let counts = match self.sum {
            Sum::Unknown => FileCounts::Unrecorded,
            _ => counts,
        };
        self.sum.add(&counts);
        self.files.insert(superfile, counts);
    }

    /// Takes the counts of the superfiles `gone` off the sum. `false` when
    /// they can't be: the sum is unknown, or holds less than a superfile
    /// recorded, which a carried sum never does. The sum then starts over.
    fn take_off(&mut self, gone: &[Uuid]) -> bool {
        let Some(sum) = self.sum.counts() else {
            return false;
        };
        for suid in gone {
            let Some(counts) = self.files.remove(suid) else {
                continue;
            };
            let counts = match counts {
                FileCounts::NoValues => continue,
                FileCounts::Unrecorded => return false,
                FileCounts::Values(counts) => counts,
            };
            let less = counts.entries().iter().map(|(v, n)| (v, *n));
            let Some(left) = take_off(mem::take(sum), less) else {
                return false;
            };
            *sum = left;
        }
        true
    }

    /// The sum as counts, ordered by value; `None` when it is unknown.
    fn counts(&mut self) -> Option<ScalarValueCounts> {
        if let Sum::Counts(sum) = &mut self.sum {
            let listed = match sum.is_empty() {
                true => Some(ScalarValueCounts::empty()),
                false => ScalarValueCounts::from_entries(mem::take(sum).into_iter().collect()),
            };
            self.sum = listed.map_or(Sum::Unknown, Sum::Listed);
        }
        match &self.sum {
            Sum::Listed(listed) => Some(listed.clone()),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{ptr, sync::Weak, thread};

    use arrow_array::{ArrayRef, Int64Array};
    use bytes::Bytes;
    use tempfile::TempDir;
    use tokio::runtime::Runtime;

    use super::*;
    use crate::{
        storage::{LocalFsStorageProvider, StorageProvider},
        superfile::vector::layout::VectorLayout,
        supertable::{
            manifest::{
                ScalarStatsAgg, SuperfileUri,
                list::FtsSummaryAgg,
                part::ContentHash,
                summaries::{
                    MANIFEST_SUMMARIES_DIR, SummariesSection, head_length, summaries_uri,
                    test_support::{
                        BudgetedCache, budgeted_cache, reading, section_bytes, sectioned_through,
                    },
                },
            },
            reader_cache::disk::HeapBudget,
        },
        test_helpers::{
            fault_storage::{FaultOp, FaultStorage},
            fid,
        },
    };

    /// A superfile whose column `n` holds `values`, its statistics decoded.
    fn superfile(values: Vec<i64>) -> Arc<SuperfileEntry> {
        superfile_of(Arc::new(Int64Array::from(values)))
    }

    /// A superfile whose column `n` is `column`, its statistics decoded.
    fn superfile_of(column: ArrayRef) -> Arc<SuperfileEntry> {
        let mut stats = HashMap::new();
        stats.insert(
            fid("n"),
            ScalarStatsAgg::from_column(&column).expect("i64 is orderable"),
        );
        Arc::new(SuperfileEntry {
            constant_columns: None,
            physical_schema: None,
            stem: None,
            birth_version: 0,
            superfile_id: Uuid::new_v4(),
            uri: SuperfileUri::new_v4(),
            n_docs: 1,
            id_min: 0,
            id_max: 0,
            scalar_stats: stats.into(),
            fts_summary: HashMap::<FieldId, FtsSummaryAgg>::new(),
            vector_summary: HashMap::new(),
            partition_key: Vec::new(),
            partition_hint: None,
            vector_layout: VectorLayout::Ivf,
            subsection_offsets: None,
        })
    }

    /// `entries` as one commit hands them to readers: each reading its row
    /// of one summaries section written over all of them, as a part's
    /// entries do. Returns the section too, so a test can watch it.
    fn sectioned(
        entries: &[Arc<SuperfileEntry>],
    ) -> (Vec<Arc<SuperfileEntry>>, Arc<SummariesSection>) {
        let bytes = Bytes::from(section_bytes(entries));
        let section = Arc::new(SummariesSection::parse(bytes).expect("parse"));
        (reading(entries, &section), section)
    }

    fn counts(carry: &ValueCountCarry, files: &[Arc<SuperfileEntry>]) -> Vec<(i64, u64)> {
        let counts = carry
            .sum(fid("n"), &DataType::Int64, files)
            .expect("exact counts");
        let mut out: Vec<(i64, u64)> = counts
            .entries()
            .iter()
            .map(|(value, count)| match value {
                ScalarValue::Int64(Some(v)) => (*v, *count),
                other => panic!("unexpected value {other:?}"),
            })
            .collect();
        out.sort_unstable();
        out
    }

    /// Each commit rewrites the latest part's summaries section over all of
    /// its superfiles, and hands out fresh entries reading the new one. The
    /// carry must not hold the entries it first saw: each would keep the
    /// section of its own commit alive, so a table read between commits
    /// would hold one superseded section per commit, each as large as the
    /// part was then.
    #[test]
    fn a_carried_sum_keeps_no_superseded_section_alive() {
        let first = superfile(vec![1, 2, 2]);
        let second = superfile(vec![2, 3]);
        let carry = ValueCountCarry::default();

        let (at_first_commit, first_section) = sectioned(&[Arc::clone(&first)]);
        assert_eq!(counts(&carry, &at_first_commit), vec![(1, 1), (2, 2)]);
        let superseded: Weak<SummariesSection> = Arc::downgrade(&first_section);
        drop((at_first_commit, first_section));

        let (at_second_commit, _second_section) =
            sectioned(&[Arc::clone(&first), Arc::clone(&second)]);
        assert_eq!(
            counts(&carry, &at_second_commit),
            vec![(1, 1), (2, 3), (3, 1)]
        );
        assert!(
            superseded.upgrade().is_none(),
            "the carry keeps the first commit's summaries section alive"
        );
    }

    /// The counts are built once for a set of superfiles, and anew when one
    /// joins or leaves.
    #[test]
    fn the_counts_are_built_once_for_a_set_of_superfiles() {
        let first = superfile(vec![1, 2, 2]);
        let second = superfile(vec![2, 3]);
        let carry = ValueCountCarry::default();
        let sum = |files: &[Arc<SuperfileEntry>]| {
            carry
                .sum(fid("n"), &DataType::Int64, files)
                .expect("exact counts")
        };

        let one = [Arc::clone(&first)];
        let both = [first, second];
        let built = sum(&one);
        assert!(ptr::eq(built.entries(), sum(&one).entries()));
        assert_eq!(counts(&carry, &both), vec![(1, 1), (2, 3), (3, 1)]);
        assert_eq!(counts(&carry, &one), vec![(1, 1), (2, 2)]);
        assert_eq!(counts(&carry, &both[1..]), vec![(2, 1), (3, 1)]);
    }

    /// Readers of an older and a newer snapshot that ask together each get the
    /// sum over their own superfiles.
    #[test]
    fn each_snapshot_gets_its_own_sum_while_another_is_summed() {
        const TURNS: usize = 500;
        let old = [superfile(vec![1, 2, 2]), superfile(vec![4])];
        let new = [Arc::clone(&old[0]), superfile(vec![2, 3])];
        let carry = ValueCountCarry::default();
        thread::scope(|scope| {
            for turn in 0..4 {
                let (files, want) = match turn % 2 {
                    0 => (&old, vec![(1, 1), (2, 2), (4, 1)]),
                    _ => (&new, vec![(1, 1), (2, 3), (3, 1)]),
                };
                let carry = &carry;
                scope.spawn(move || {
                    for _ in 0..TURNS {
                        assert_eq!(counts(carry, files), want);
                    }
                });
            }
        });
    }

    /// Once the sum is unknown, a superfile that comes is recorded by its id
    /// alone: its counts are never read again, so they are not decoded and
    /// kept.
    #[test]
    fn a_superfile_added_to_an_unknown_sum_keeps_no_counts() {
        let past_the_limit = superfile((0..=MAX_TABLE_VALUE_COUNTS as i64).collect());
        let later = superfile(vec![1, 2]);
        let carry = ValueCountCarry::default();

        assert!(
            carry
                .sum(fid("n"), &DataType::Int64, &[Arc::clone(&past_the_limit)])
                .is_none()
        );
        assert!(
            carry
                .sum(
                    fid("n"),
                    &DataType::Int64,
                    &[Arc::clone(&past_the_limit), Arc::clone(&later)]
                )
                .is_none()
        );
        let columns = carry.columns.lock().expect("lock");
        let kept = &columns[&fid("n")].files[&later.superfile_id];
        assert!(
            matches!(kept, FileCounts::Unrecorded),
            "kept {kept:?} for a superfile added to an unknown sum"
        );
    }

    /// A superfile that leaves is taken off with the counts it added, kept
    /// without its entry.
    #[test]
    fn a_superfile_that_leaves_is_taken_off_the_carried_sum() {
        let first = superfile(vec![1, 2, 2]);
        let second = superfile(vec![2, 3]);
        let carry = ValueCountCarry::default();

        let (both, _section) = sectioned(&[Arc::clone(&first), Arc::clone(&second)]);
        assert_eq!(counts(&carry, &both), vec![(1, 1), (2, 3), (3, 1)]);
        let (after_compaction, _section) = sectioned(&[Arc::clone(&second)]);
        assert_eq!(counts(&carry, &after_compaction), vec![(2, 1), (3, 1)]);
    }

    // ---- Per-row readers over a part whose group is not kept ----

    /// Superfiles in the part the per-row readers walk: several, so a reader that decoded the
    /// part's group once per row would show it.
    const PART_SUPERFILES: usize = 6;
    /// A budget every test group fits in.
    const ROOMY_BUDGET_BYTES: u64 = 1 << 40;
    /// The superfiles the readers take off the part's total in `counts_without`.
    const TAKEN_OFF: usize = 2;

    /// One part of [`PART_SUPERFILES`] superfiles, its section read through a metadata cache
    /// counted against `budget`, so its decoded group counts there.
    struct BudgetedPart {
        _cache: BudgetedCache,
        entries: Vec<Arc<SuperfileEntry>>,
        section: Arc<SummariesSection>,
    }

    async fn budgeted_part(budget: &'static HeapBudget) -> BudgetedPart {
        let plain: Vec<Arc<SuperfileEntry>> = (0..PART_SUPERFILES as i64)
            .map(|i| superfile(vec![i, i + 1, i + 1]))
            .collect();
        let cache = budgeted_cache(budget);
        let (entries, section) = sectioned_through(&cache.cache, &plain).await;
        BudgetedPart {
            _cache: cache,
            entries,
            section,
        }
    }

    /// Assert one call of `read` over `part` decodes the part's group exactly once, though it
    /// reads every row, and that the group, never kept, is gone once the call returns.
    fn assert_decodes_once<T>(part: &BudgetedPart, what: &str, read: impl FnOnce() -> T) -> T {
        let before = part.section.group_decodes();
        let read = read();
        assert_eq!(
            part.section.group_decodes() - before,
            1,
            "{what}: one decode per call"
        );
        assert_eq!(
            part.section.kept_groups(),
            0,
            "{what}: the group goes after the call"
        );
        read
    }

    /// The per-row readers walk a part's entries holding its group for the walk: past the group
    /// line, where no group is kept, each call decodes it once rather than once per row, lets it
    /// go when it ends, and answers as with the group kept.
    #[tokio::test]
    async fn past_the_group_line_a_per_row_reader_decodes_a_part_once_a_call() {
        let roomy = HeapBudget::with_budget(Some(ROOMY_BUDGET_BYTES));
        let kept = budgeted_part(roomy).await;
        let expected_counts = counts_of(&kept.entries, fid("n")).expect("counts");
        let total = ValueCountCarry::default()
            .sum(fid("n"), &DataType::Int64, &kept.entries)
            .expect("exact counts");
        let expected_without =
            counts_without(&total, &kept.entries[..TAKEN_OFF], fid("n")).expect("counts");
        assert!(
            kept.section.kept_groups() > 0,
            "under the line, the group is kept"
        );

        let budget = HeapBudget::with_budget(Some(ROOMY_BUDGET_BYTES));
        budget.set_past_run_line(true);
        let part = budgeted_part(budget).await;
        let counts = assert_decodes_once(&part, "counts_of", || counts_of(&part.entries, fid("n")));
        assert_eq!(counts, Some(expected_counts));
        let without = assert_decodes_once(&part, "counts_without", || {
            counts_without(&total, &part.entries[..TAKEN_OFF], fid("n"))
        });
        assert_eq!(without, Some(expected_without));
        let sum = assert_decodes_once(&part, "the carried sum", || {
            ValueCountCarry::default().sum(fid("n"), &DataType::Int64, &part.entries)
        });
        assert_eq!(sum, Some(total));
    }

    /// `entries` reading one section on `storage` that they open by its header and read their
    /// groups of from storage, as a handle with no metadata cache does.
    fn stored(
        entries: &[Arc<SuperfileEntry>],
        storage: Arc<dyn StorageProvider>,
    ) -> Vec<Arc<SuperfileEntry>> {
        let bytes = section_bytes(entries);
        let hash = ContentHash::of(&bytes);
        let uri = summaries_uri(&hash);
        Runtime::new()
            .expect("runtime")
            .block_on(storage.put_overwrite(&uri, Bytes::from(bytes.clone())))
            .expect("store");
        let head = Bytes::from(bytes[..head_length(&bytes).expect("head")].to_vec());
        let section =
            SummariesSection::open_stored(head, bytes.len(), hash, storage, uri).expect("open");
        reading(entries, &Arc::new(section))
    }

    /// Superfiles in the stopping test: many, so a sum that read past its unknown point would
    /// decode far more than it stops at.
    const STOPPING_SUPERFILES: usize = 200;
    /// Distinct values in each of the stopping test's superfiles, none shared: two of them hold
    /// more than [`MAX_TABLE_VALUE_COUNTS`] together.
    const STOPPING_FILE_VALUES: usize = MAX_TABLE_VALUE_COUNTS / 2 + 1;
    /// The superfiles a cold sum reads before its counts pass the table limit.
    const UNKNOWN_AFTER: usize = 2;

    /// The stopping test's superfiles, each its own section, cold, and the count of sections
    /// whose groups have been decoded since.
    fn stopping_superfiles() -> (Vec<Arc<SuperfileEntry>>, impl Fn() -> usize) {
        let (entries, sections): (Vec<_>, Vec<_>) = (0..STOPPING_SUPERFILES)
            .map(|file| {
                let first = (file * STOPPING_FILE_VALUES) as i64;
                let values = (first..first + STOPPING_FILE_VALUES as i64).collect();
                let (mut entries, section) = sectioned(&[superfile(values)]);
                (entries.remove(0), section)
            })
            .unzip();
        let decodes = move || sections.iter().map(|section| section.group_decodes()).sum();
        assert_eq!(decodes(), 0, "cold");
        (entries, decodes)
    }

    /// A cold sum stops reading a column's value tables once the counts it has read pass the
    /// table limit: the sum is unknown then whatever the rest hold, so the superfiles after it
    /// are not decoded at all.
    #[test]
    fn a_cold_sum_stops_reading_once_it_is_unknown() {
        let (entries, decodes) = stopping_superfiles();
        let carry = ValueCountCarry::default();
        assert!(
            carry.sum(fid("n"), &DataType::Int64, &entries).is_none(),
            "past the table limit the sum is unknown"
        );
        assert!(
            decodes() <= UNKNOWN_AFTER,
            "decoded {} superfiles' groups, not the {UNKNOWN_AFTER} it needed",
            decodes()
        );
    }

    /// `counts_of` stops the same way.
    #[test]
    fn counts_of_stops_reading_once_it_is_unknown() {
        let (entries, decodes) = stopping_superfiles();
        assert_eq!(counts_of(&entries, fid("n")), None);
        assert!(
            decodes() <= UNKNOWN_AFTER,
            "decoded {} superfiles' groups, not the {UNKNOWN_AFTER} it needed",
            decodes()
        );
    }

    /// `counts_of` is exact up to the table limit, a superfile of nulls adding nothing and one
    /// holding nulls adding only its values, and unknown one value past it.
    #[test]
    fn counts_of_is_exact_up_to_the_table_limit() {
        let limit = MAX_TABLE_VALUE_COUNTS as i64;
        let counts = |distinct: i64| {
            let half = distinct / 2;
            let files = [
                superfile_of(Arc::new(Int64Array::from_iter(
                    (0..half).map(Some).chain([None, None]),
                ))),
                superfile_of(Arc::new(Int64Array::from(vec![None; 3]))),
                superfile((half - 1..distinct).collect()),
            ];
            let (entries, _section) = sectioned(&files);
            counts_of(&entries, fid("n"))
        };
        for distinct in [limit - 1, limit] {
            let counts = counts(distinct).expect("exact at or under the limit");
            assert_eq!(counts.len(), distinct as usize);
            assert_eq!(counts[&ScalarValue::Int64(Some(distinct / 2 - 1))], 2);
            assert_eq!(counts.values().sum::<u64>(), distinct as u64 + 1);
        }
        assert_eq!(counts(limit + 1), None, "one value past the limit");
    }

    /// A superfile whose statistics group could not be read from storage gives no counts, and
    /// the carry keeps nothing of it: once storage serves the group again, the next sum reads it
    /// and is exact, rather than kept unknown as a superfile that recorded no counts.
    #[test]
    fn an_unreadable_group_is_read_again_by_the_next_sum() {
        let dir = TempDir::new().expect("tempdir");
        let local: Arc<dyn StorageProvider> =
            Arc::new(LocalFsStorageProvider::new(dir.path()).expect("provider"));
        let faults = FaultStorage::wrap(local);
        let entries = stored(
            &[superfile(vec![1, 2, 2]), superfile(vec![2, 3])],
            Arc::clone(&faults) as Arc<dyn StorageProvider>,
        );
        let carry = ValueCountCarry::default();
        faults.fail(FaultOp::GetRange, MANIFEST_SUMMARIES_DIR, usize::MAX);
        faults.fail(FaultOp::Get, MANIFEST_SUMMARIES_DIR, usize::MAX);
        assert!(
            carry.sum(fid("n"), &DataType::Int64, &entries).is_none(),
            "an unreadable group gives no counts"
        );
        assert!(faults.fired() > 0, "the group read failed");
        faults.clear();
        assert!(
            entries[0].scalar_stats.readable(),
            "storage serves it again"
        );
        assert_eq!(counts(&carry, &entries), vec![(1, 1), (2, 3), (3, 1)]);
    }
}
