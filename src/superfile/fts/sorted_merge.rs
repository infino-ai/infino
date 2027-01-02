// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Merge the FTS indexes of already-built superfiles term by term.
//!
//! Every input's dictionary is in term order, so a k-way merge over the
//! inputs' dictionaries yields the output terms in final order, with no
//! corpus-sized accumulator; peak memory is one term's postings across all
//! inputs. When every remap rises, a term's postings joined in input order
//! are already sorted by output doc id. When one does not (the merge chose
//! its own doc order, or an input stores its docs under one), that one
//! term's postings are sorted before they are emitted.
//!
//! The walk over the dictionaries and the writes stay in term order on one
//! thread. Between them, each batch of terms is read, sorted and encoded in
//! parallel: a term's work depends on nothing outside the term.

use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    io::Error,
    iter::once,
    mem,
    ops::Range,
    str::from_utf8,
    sync::{
        Arc, Mutex, PoisonError,
        mpsc::{channel, sync_channel},
    },
    thread,
    time::{Duration, Instant},
    vec,
};

use bytes::Bytes;
use rayon::{current_num_threads, prelude::*};

use crate::{
    memory::{Charge, ConnectionMemoryBudget},
    superfile::{
        BuildError, FtsError, SuperfileReader,
        fts::{positions::TermRuns, reader::FtsReader},
        id_space::FtsDocId,
    },
    utils::{terms::DictEntry, trace::record},
};

/// Terms each input cursor reads from its dictionary at a time.
pub(crate) const TERMS_PER_CHUNK: usize = 4096;

/// Key ranges a large column's dictionaries are walked in, side by side.
/// The walk is a heap over every input's cursor, one term at a time, and on
/// a merge of 68 inputs and 9M terms it ran 11 s on its one thread while the
/// encodes it fed took 7: the finish waited on it. Each range's walk runs
/// on a thread of its own, and its batches are taken in range order, so the
/// terms are written in the same order. A later range's batches wait whole
/// until the ranges before them are taken: they hold the terms and their
/// inputs' dictionary values, not postings, about a hundred bytes a term.
const WALK_RANGES: usize = 4;

/// Terms a column's sampled input must hold before its walk is split into
/// [`WALK_RANGES`]: a small merge walks in one range as before.
const WALK_SPLIT_MIN_TERMS: usize = if cfg!(test) { 8 } else { 1 << 16 };

/// Encoded batches the writer may fall behind the encodes by. One keeps
/// a batch's writes beside the next batch's encodes, which is the whole
/// overlap there is: a merge of 68 inputs and 9M terms spent 6 s of its
/// 11 s dispatching encodes and 4.5 s writing, one after the other per
/// batch. More would hold more encoded postings for no further overlap.
const ENCODED_BATCHES_AHEAD: usize = 1;

/// Most terms in one parallel batch. Tiny under test, so the merge tests
/// cross a batch boundary at every kind of term they build.
const BATCH_TERMS: usize = if cfg!(test) { 3 } else { 1 << 16 };

/// Most postings in one batch, so its decoded postings stay bounded in
/// memory whatever the thread count: about 40 bytes each while merged,
/// plus 4 per position. A term with more postings is a batch of its own.
const BATCH_POSTINGS: u64 = if cfg!(test) { 1_200 } else { 1 << 24 };

/// Most terms one parallel task takes, so it takes a worker's scratch once
/// per few hundred terms rather than once per term. Small under test, so
/// a task on one thread takes several terms of a tiny batch.
const TASK_TERMS: usize = if cfg!(test) { 2 } else { 256 };

/// Tasks each thread gets from a batch, at least, when the batch has
/// enough terms. A small batch, such as one of very common terms, is still
/// spread over every thread. One under test, with [`TASK_TERMS`].
const TASKS_PER_THREAD: usize = if cfg!(test) { 1 } else { 4 };

/// Most bytes a worker's merge buffers may keep between terms. A worker
/// that merged a larger term drops them, so a few very common terms do not
/// leave every worker holding buffers of their size. The caller's state
/// is not counted; it trims its own. Tiny under test, so
/// the merge tests drop them after their long terms.
const KEEP_WORK_BYTES: usize = if cfg!(test) { 1 << 10 } else { 16 << 20 };

/// Scratch a sort takes per posting: its key and the counting pass's other
/// side, its tf and its run start. The counting buckets come beside it, a
/// fixed size per pass.
const SORT_BYTES_PER_POSTING: usize = 2 * size_of::<u64>() + size_of::<u32>() + size_of::<usize>();

/// A buffer grows by doubling, so it holds at most twice what it was
/// filled with.
const BUFFER_GROWTH: u64 = 2;

/// What [`merge_column`] charges at the most beside its encodes and its
/// workers' buffers, for a column whose inputs hold `input_rows` rows and
/// `term_pairs` terms, each counted once per input holding it and
/// `term_bytes` long: each input's packed remap, and every term walked. A
/// later key range's walk runs on without bound, so all of a column's
/// terms may be walked before its first is written. A batch's term and
/// value buffers fill whole, but its term bytes may have grown past them.
pub(crate) fn column_merge_bytes(input_rows: u64, term_pairs: u64, term_bytes: u64) -> u64 {
    let walked = (size_of::<(usize, DictEntry)>() + size_of::<PendingTerm>()) as u64
        + BUFFER_GROWTH * term_bytes;
    input_rows
        .saturating_mul(size_of::<u32>() as u64)
        .saturating_add(term_pairs.saturating_mul(walked))
}

/// One merge input: a superfile and where its rows land in the output.
pub(crate) struct SortedInput {
    pub(crate) reader: Arc<SuperfileReader>,
    /// The output blob doc id each of this input's own doc ids becomes;
    /// `None` drops the row. Output ids must be unique across all inputs.
    pub(crate) remap: Vec<Option<FtsDocId>>,
}

/// Merge `column_id` across `inputs`: for every term that still has a
/// surviving posting, `encode(state, postings, runs)` builds its output
/// and `write(term, output)` places it. `postings` are
/// `(output_doc_id, tf)`, doc ids ascending; `runs` holds each posting's
/// position run, decoded (empty for a non-positional column).
///
/// `encode` runs on many threads at once, each call with a worker state
/// made by `new_state`; `write` runs on a thread of its own, once per
/// term, in term order, a batch behind the encodes. Returns the worker
/// states, so the caller can fold what they gathered.
///
/// With a `budget`, the merge charges it what it holds as it holds it:
/// each walked batch, each encoded batch by `held_bytes` of its terms until
/// it is written, and each worker's buffers.
pub(crate) fn merge_column<S: Send, T: Send>(
    inputs: &[SortedInput],
    column_id: u32,
    budget: Option<&Arc<ConnectionMemoryBudget>>,
    new_state: impl Fn() -> S + Sync,
    encode: impl Fn(&mut S, &[(u32, u32)], TermRuns<'_>) -> Result<T, BuildError> + Sync,
    held_bytes: impl Fn(&T) -> usize,
    mut write: impl FnMut(&str, T) -> Result<(), BuildError> + Send,
) -> Result<Vec<S>, BuildError> {
    let readers = inputs
        .iter()
        .map(|input| input.reader.fts().ok_or(BuildError::BatchReadError))
        .collect::<Result<Vec<_>, _>>()?;
    // Each input's dictionary, fetched once and shared by every range's
    // cursor: on a lazy source each fetch is a full-dictionary read.
    let dicts = readers
        .iter()
        .map(|fts| fts.dict_bytes())
        .collect::<Result<Vec<_>, _>>()
        .map_err(read_error)?;
    let ranges = walk_ranges(&readers, &dicts, column_id)?;

    let (remaps, _remaps_held) =
        packed_remaps(inputs.iter().map(|input| input.remap.as_slice()), budget);
    let work = BatchWork {
        readers: &readers,
        remaps: &remaps,
        column_id,
        budget,
        workers: Mutex::new(Vec::new()),
        new_state: &new_state,
        encode: &encode,
    };
    // The walk over the dictionaries runs ahead on threads of its own, one
    // per key range, so the next batch is gathered while this one is merged
    // and written. A range's walk runs on without bound, since nothing takes
    // a later range's batches until the ranges before it are done; a batch
    // holds terms and dictionary values, not postings. Batches are taken
    // range by range in the order they were walked, so the terms are
    // written in order.
    let (senders, receivers): (Vec<_>, Vec<_>) = (0..ranges.len())
        .map(|_| channel::<Result<Batch, BuildError>>())
        .unzip();
    // Three stages on three threads: the walk gathers batches, this thread
    // dispatches each batch's encodes to the pool, and the writer writes
    // the encoded terms out in order, a batch behind. Where this thread's
    // time goes: waiting on the walk, dispatching, and at the end waiting
    // for the writer.
    let (mut waited, mut encoded, mut written) = (Duration::ZERO, Duration::ZERO, Duration::ZERO);
    let (encoded_tx, encoded_rx) =
        sync_channel::<(Batch, Vec<Option<T>>, Charge)>(ENCODED_BATCHES_AHEAD);
    thread::scope(|scope| -> Result<(), BuildError> {
        let (readers, dicts) = (&readers, &dicts);
        for ((start, end), sender) in ranges.into_iter().zip(senders) {
            scope.spawn(move || {
                let walk = walk_range(readers, dicts, column_id, start, end, |mut batch| {
                    batch.charge(budget);
                    sender.send(Ok(batch)).is_ok()
                });
                if let Err(e) = walk {
                    let _ = sender.send(Err(e));
                }
            });
        }
        let mut walked = receivers.into_iter().flatten();
        let writer = scope.spawn(move || -> Result<Duration, BuildError> {
            let mut written = Duration::ZERO;
            // Each batch's charges are given back once it is written.
            for (batch, merged, _held) in encoded_rx {
                let started = Instant::now();
                write_batch(&batch, merged, &mut write)?;
                written += started.elapsed();
            }
            Ok(written)
        });
        loop {
            let started = Instant::now();
            let Some(batch) = walked.next() else {
                break;
            };
            waited += started.elapsed();
            let batch = batch?;
            let started = Instant::now();
            let merged = work.encode(&batch)?;
            let held = charge_encoded(&merged, &held_bytes, budget);
            encoded += started.elapsed();
            // The writer is gone only after an error of its own, which the
            // join below reports.
            if encoded_tx.send((batch, merged, held)).is_err() {
                break;
            }
        }
        drop(encoded_tx);
        written = writer.join().map_err(|_| {
            BuildError::Io(Error::other(
                "fts sorted merge: the writer thread ended without a result",
            ))
        })??;
        Ok(())
    })?;
    record("walk_wait_ms", waited.as_millis() as u64);
    record("encode_ms", encoded.as_millis() as u64);
    record("write_ms", written.as_millis() as u64);

    Ok(work
        .workers
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
        .into_iter()
        .map(|(_, s)| s)
        .collect())
}

/// A dropped row in a packed remap. No output doc id takes it: a blob
/// holds fewer than `u32::MAX` documents.
const DROPPED: u32 = u32::MAX;

/// Each input's remap packed one `u32` a row, charged to `budget` while the merge holds them.
fn packed_remaps<'a>(
    remaps: impl IntoIterator<Item = &'a [Option<FtsDocId>]>,
    budget: Option<&Arc<ConnectionMemoryBudget>>,
) -> (Vec<Vec<u32>>, Charge) {
    let packed: Vec<Vec<u32>> = remaps.into_iter().map(packed_remap).collect();
    let held = Charge::of(budget, || {
        packed
            .iter()
            .map(|remap| remap.capacity() * size_of::<u32>())
            .sum()
    });
    (packed, held)
}

/// Charge an encoded batch's terms to `budget`, `held_bytes` each, until they are written.
fn charge_encoded<T>(
    merged: &[Option<T>],
    held_bytes: impl Fn(&T) -> usize,
    budget: Option<&Arc<ConnectionMemoryBudget>>,
) -> Charge {
    Charge::of(budget, || merged.iter().flatten().map(held_bytes).sum())
}

/// `remap` as the walk reads it, one `u32` a row: the output doc id, or
/// [`DROPPED`]. Every posting the walk reads looks its doc up here, and a
/// rare term's lookups land anywhere in the input; at four bytes a row
/// rather than eight, half as many of them miss the cache.
fn packed_remap(remap: &[Option<FtsDocId>]) -> Vec<u32> {
    remap
        .iter()
        .map(|out| {
            out.map_or(DROPPED, |out| {
                debug_assert_ne!(
                    out.get(),
                    DROPPED,
                    "an output doc id never takes the dropped mark"
                );
                out.get()
            })
        })
        .collect()
}

/// A key range of a column's walk: from `start` (none: the first term)
/// up to but not including `end` (none: past the last).
type WalkRange = (Option<Vec<u8>>, Option<Vec<u8>>);

/// The key ranges a column's walk runs in: [`WALK_RANGES`] cut at even
/// quantiles of the largest input's terms, or one when that input is small.
fn walk_ranges(
    readers: &[&FtsReader],
    dicts: &[Bytes],
    column_id: u32,
) -> Result<Vec<WalkRange>, BuildError> {
    let Some(largest) = (0..readers.len()).max_by_key(|&i| dicts[i].len()) else {
        return Ok(vec![(None, None)]);
    };
    let mut cursor = TermChunks::new(
        readers[largest],
        dicts[largest].clone(),
        column_id,
        None,
        None,
    );
    let mut terms: Vec<Vec<u8>> = Vec::new();
    while let Some((term, _)) = cursor.next().map_err(read_error)? {
        terms.push(term);
    }
    if terms.len() < WALK_SPLIT_MIN_TERMS {
        return Ok(vec![(None, None)]);
    }
    let cuts: Vec<Vec<u8>> = (1..WALK_RANGES)
        .map(|r| terms[terms.len() * r / WALK_RANGES].clone())
        .collect();
    let mut ranges = Vec::with_capacity(WALK_RANGES);
    let mut start = None;
    for cut in cuts {
        ranges.push((start.take(), Some(cut.clone())));
        start = Some(cut);
    }
    ranges.push((start, None));
    Ok(ranges)
}

/// Walk the terms of `start..end` across every input, in term order,
/// gathering them into batches for `emit`.
fn walk_range(
    readers: &[&FtsReader],
    dicts: &[Bytes],
    column_id: u32,
    start: Option<Vec<u8>>,
    end: Option<Vec<u8>>,
    emit: impl FnMut(Batch) -> bool,
) -> Result<(), BuildError> {
    let mut cursors: Vec<TermChunks> = readers
        .iter()
        .zip(dicts)
        .map(|(fts, dict)| {
            TermChunks::new(fts, dict.clone(), column_id, start.clone(), end.clone())
        })
        .collect();
    // Min-heap of each input's current term; ties pop in input order.
    let mut heap = BinaryHeap::new();
    let mut values = Vec::with_capacity(readers.len());
    for (i, cursor) in cursors.iter_mut().enumerate() {
        let next = cursor.next().map_err(read_error)?;
        values.push(next.as_ref().map(|(_, value)| *value));
        if let Some((term, _)) = next {
            heap.push(Reverse((term, i)));
        }
    }
    walk_batches(readers, &mut cursors, &mut heap, &mut values, emit)
}
/// Walk the inputs' dictionaries in term order, gathering terms into
/// batches and handing each to `emit` in order; the last, possibly empty,
/// batch too. Stops early once `emit` returns false.
fn walk_batches(
    readers: &[&FtsReader],
    cursors: &mut [TermChunks<'_>],
    heap: &mut BinaryHeap<Reverse<(Vec<u8>, usize)>>,
    values: &mut [Option<DictEntry>],
    mut emit: impl FnMut(Batch) -> bool,
) -> Result<(), BuildError> {
    let mut batch = Batch::default();
    // The current term's inputs, gathered before it joins a batch.
    let mut term_inputs: Vec<(usize, DictEntry)> = Vec::new();
    while let Some(Reverse((term, first))) = heap.pop() {
        term_inputs.clear();
        let mut term_postings = 0u64;
        let mut next_input = Some(first);
        while let Some(i) = next_input {
            let value = values[i].ok_or(BuildError::BatchReadError)?;
            term_inputs.push((i, value));
            term_postings += u64::from(
                readers[i]
                    .term_postings_at_most(value)
                    .map_err(read_error)?,
            );
            let next = cursors[i].next().map_err(read_error)?;
            values[i] = next.as_ref().map(|(_, value)| *value);
            if let Some((next_term, _)) = next {
                heap.push(Reverse((next_term, i)));
            }
            next_input = match heap.peek() {
                Some(Reverse((t, _))) if *t == term => heap.pop().map(|Reverse((_, i))| i),
                _ => None,
            };
        }
        // A term that would take the batch past its postings starts a new one.
        if !batch.terms.is_empty()
            && batch.postings + term_postings > BATCH_POSTINGS
            && !emit(mem::take(&mut batch))
        {
            return Ok(());
        }
        let term_start = batch.term_bytes.len();
        batch.term_bytes.extend_from_slice(&term);
        let inputs_start = batch.inputs.len();
        batch.inputs.extend_from_slice(&term_inputs);
        batch.postings += term_postings;
        batch.terms.push(PendingTerm {
            term: term_start..batch.term_bytes.len(),
            inputs: inputs_start..batch.inputs.len(),
        });
        if (batch.terms.len() >= BATCH_TERMS || batch.postings >= BATCH_POSTINGS)
            && !emit(mem::take(&mut batch))
        {
            return Ok(());
        }
    }
    emit(batch);
    Ok(())
}

/// Terms per task for a batch of `n_terms`.
fn task_terms(n_terms: usize) -> usize {
    (n_terms / (current_num_threads() * TASKS_PER_THREAD)).clamp(1, TASK_TERMS)
}

/// One term waiting in a batch: where its bytes and its inputs'
/// dictionary values sit in the batch's shared buffers.
struct PendingTerm {
    term: Range<usize>,
    inputs: Range<usize>,
}

/// Terms walked off the dictionaries, waiting to be merged together.
#[derive(Default)]
struct Batch {
    terms: Vec<PendingTerm>,
    term_bytes: Vec<u8>,
    /// `(input, that input's dictionary value)` for every term's inputs.
    inputs: Vec<(usize, DictEntry)>,
    postings: u64,
    /// The batch's charge, from its walk until it is written.
    held: Charge,
}

impl Batch {
    /// Charge the batch to `budget` until it is written.
    fn charge(&mut self, budget: Option<&Arc<ConnectionMemoryBudget>>) {
        self.held = Charge::of(budget, || self.held_bytes());
    }

    /// Heap bytes the batch's terms and dictionary values hold.
    fn held_bytes(&self) -> usize {
        self.terms.capacity() * size_of::<PendingTerm>()
            + self.term_bytes.capacity()
            + self.inputs.capacity() * size_of::<(usize, DictEntry)>()
    }
}

/// One worker's buffers for merging a term.
#[derive(Default)]
struct TermWork {
    postings: Vec<(u32, u32)>,
    runs: Vec<u32>,
    /// Where each posting's run starts in `runs`.
    run_starts: Vec<usize>,
    positions_buf: Vec<u32>,
    sort_scratch: SortScratch,
    /// The buffers' charge: their high-water, raised only when they grow
    /// past it, so the budget moves with their growth, not per term.
    held: Charge,
}

impl TermWork {
    /// Empty buffers, charged to `budget` as they grow.
    fn new(budget: Option<&Arc<ConnectionMemoryBudget>>) -> Self {
        Self {
            held: Charge::on(budget),
            ..Self::default()
        }
    }

    /// After a term: drop buffers one long term grew past
    /// [`KEEP_WORK_BYTES`], and their charge with them; otherwise charge
    /// what the term grew them to.
    fn settle(&mut self) {
        let bytes = self.capacity_bytes();
        if bytes <= KEEP_WORK_BYTES {
            return self.held.at_least(bytes);
        }
        let mut held = mem::take(&mut self.held);
        held.to(0);
        *self = TermWork {
            held,
            ..TermWork::default()
        };
    }

    /// Bytes the buffers hold on to.
    fn capacity_bytes(&self) -> usize {
        self.postings.capacity() * size_of::<(u32, u32)>()
            + self.runs.capacity() * size_of::<u32>()
            + self.run_starts.capacity() * size_of::<usize>()
            + self.positions_buf.capacity() * size_of::<u32>()
            + self.sort_scratch.capacity_bytes()
    }
}

/// What every batch of one column's merge shares.
struct BatchWork<'a, S, N, E> {
    readers: &'a [&'a FtsReader],
    /// Each input's remap, packed by [`packed_remap`].
    remaps: &'a [Vec<u32>],
    column_id: u32,
    budget: Option<&'a Arc<ConnectionMemoryBudget>>,
    /// Idle workers; a task takes one and puts it back.
    workers: Mutex<Vec<(TermWork, S)>>,
    new_state: &'a N,
    encode: &'a E,
}

/// Write a batch's encoded terms out, in term order. A term whose every
/// posting was deleted leaves the output.
fn write_batch<T>(
    batch: &Batch,
    merged: Vec<Option<T>>,
    write: &mut impl FnMut(&str, T) -> Result<(), BuildError>,
) -> Result<(), BuildError> {
    for (pending, output) in batch.terms.iter().zip(merged) {
        let term = from_utf8(&batch.term_bytes[pending.term.clone()])
            .map_err(|_| BuildError::Io(Error::other("fts sorted merge: non-utf8 term")))?;
        if let Some(output) = output {
            write(term, output)?;
        }
    }
    Ok(())
}

impl<S: Send, N: Fn() -> S + Sync, E> BatchWork<'_, S, N, E> {
    /// Merge a batch's terms in parallel, then write them in term order.
    /// Encode a batch's terms on the pool, in the batch's term order.
    fn encode<T: Send>(&self, batch: &Batch) -> Result<Vec<Option<T>>, BuildError>
    where
        E: Fn(&mut S, &[(u32, u32)], TermRuns<'_>) -> Result<T, BuildError> + Sync,
    {
        Ok(batch
            .terms
            .par_chunks(task_terms(batch.terms.len()))
            .map(|chunk| self.merge_chunk(batch, chunk))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .flatten()
            .collect())
    }

    /// Merge some consecutive terms of a batch on one worker.
    fn merge_chunk<T>(
        &self,
        batch: &Batch,
        chunk: &[PendingTerm],
    ) -> Result<Vec<Option<T>>, BuildError>
    where
        E: Fn(&mut S, &[(u32, u32)], TermRuns<'_>) -> Result<T, BuildError>,
    {
        let taken = self
            .workers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop();
        let (mut work, mut state) =
            taken.unwrap_or_else(|| (TermWork::new(self.budget), (self.new_state)()));
        let merged = chunk
            .iter()
            .map(|pending| {
                let term = &batch.term_bytes[pending.term.clone()];
                let inputs = &batch.inputs[pending.inputs.clone()];
                let merged = self.merge_term(term, inputs, &mut work, &mut state);
                work.settle();
                merged
            })
            .collect();
        self.workers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push((work, state));
        merged
    }

    /// Read one term's postings from its inputs, remapped to output doc
    /// ids, sort them if they arrive out of order, and encode them. `None`
    /// when every posting was deleted.
    fn merge_term<T>(
        &self,
        term: &[u8],
        term_inputs: &[(usize, DictEntry)],
        work: &mut TermWork,
        state: &mut S,
    ) -> Result<Option<T>, BuildError>
    where
        E: Fn(&mut S, &[(u32, u32)], TermRuns<'_>) -> Result<T, BuildError>,
    {
        let TermWork {
            postings,
            runs,
            run_starts,
            positions_buf,
            ..
        } = &mut *work;
        postings.clear();
        runs.clear();
        run_starts.clear();
        let mut ascending = true;
        for &(i, value) in term_inputs {
            let remap = &self.remaps[i];
            self.readers[i]
                .for_each_posting_in(
                    self.column_id,
                    once((term, value)),
                    positions_buf,
                    |_, doc, tf, pos| {
                        let out_doc = remap[doc as usize];
                        if out_doc != DROPPED {
                            debug_assert!(
                                pos.is_empty() || pos.len() == tf as usize,
                                "sorted merge: a position run must hold tf positions"
                            );
                            ascending &= postings.last().is_none_or(|&(d, _)| d < out_doc);
                            postings.push((out_doc, tf));
                            run_starts.push(runs.len());
                            push_run_values(runs, pos);
                        }
                        Ok(())
                    },
                )
                .map_err(read_error)?;
        }
        if postings.is_empty() {
            return Ok(None);
        }
        // The read grew what it grew; the sort may grow its scratch to this
        // term's postings, so that is charged before it runs.
        let sorting = match ascending {
            true => 0,
            false => (work.postings.len() * SORT_BYTES_PER_POSTING)
                .saturating_sub(work.sort_scratch.capacity_bytes()),
        };
        let bytes = work.capacity_bytes() + sorting;
        work.held.at_least(bytes);
        let TermWork {
            postings,
            runs,
            run_starts,
            sort_scratch,
            ..
        } = work;
        let starts = match ascending {
            true => run_starts.as_slice(),
            false => sort_scratch.sort::<RADIX_MIN_POSTINGS>(postings, run_starts),
        };
        debug_assert!(
            postings.is_sorted_by(|a, b| a.0 < b.0),
            "sorted merge: output doc ids must be unique"
        );
        let term_runs = TermRuns::Values {
            values: runs,
            starts,
        };
        (self.encode)(state, postings, term_runs).map(Some)
    }
}

/// Postings from this many up are ordered by counting passes over their
/// doc ids; fewer by a comparison sort of their packed keys, which wins
/// while a pass's buckets outnumber the postings it would move.
const RADIX_MIN_POSTINGS: usize = 512;

/// Widest doc-id digit one counting pass orders by. Its buckets, 8 KiB of
/// counts, stay in L1 while the pass scatters; a 1-2M document output
/// takes two passes.
const RADIX_MAX_DIGIT_BITS: u32 = 11;

/// Reused buffers for sorting one term's postings by output doc id.
///
/// A posting is sorted as one `u64` key, its doc id less the term's
/// smallest above its index, so the sort moves eight bytes a posting and
/// compares plain integers; the tfs and run starts are gathered by index
/// once it is done. Doc ids are unique within a term, so every correct
/// order is the same order.
#[derive(Default)]
struct SortScratch {
    /// `(doc_id - min) << 32 | posting index` per posting.
    keys: Vec<u64>,
    /// The other side of a counting pass.
    spare: Vec<u64>,
    /// The counting passes' buckets, one run of them per pass.
    counts: Vec<u32>,
    /// Each posting's tf, in the order before the sort.
    tfs: Vec<u32>,
    /// The run starts in sorted order.
    starts: Vec<usize>,
}

impl SortScratch {
    /// Sort `postings` in place by doc id and return `run_starts` in the
    /// same order. Only the starts move; the run values stay where they are.
    ///
    /// `RADIX_MIN` postings and up are ordered by counting passes, fewer by
    /// a comparison sort. The merge passes [`RADIX_MIN_POSTINGS`]; a test
    /// picks its own, so it can reach both sorts with inputs of any size.
    fn sort<const RADIX_MIN: usize>(
        &mut self,
        postings: &mut [(u32, u32)],
        run_starts: &[usize],
    ) -> &[usize] {
        let (mut min, mut max) = (u32::MAX, 0u32);
        for &(doc, _) in postings.iter() {
            min = min.min(doc);
            max = max.max(doc);
        }
        self.keys.clear();
        self.keys.extend(
            postings
                .iter()
                .enumerate()
                .map(|(i, &(doc, _))| (u64::from(doc - min) << u32::BITS) | i as u64),
        );
        self.tfs.clear();
        self.tfs.extend(postings.iter().map(|&(_, tf)| tf));
        match self.keys.len() >= RADIX_MIN {
            true => self.count_sort(u32::BITS - (max - min).leading_zeros()),
            false => self.keys.sort_unstable(),
        }
        self.starts.clear();
        for (slot, &key) in postings.iter_mut().zip(&self.keys) {
            let i = key as u32 as usize;
            *slot = (min + (key >> u32::BITS) as u32, self.tfs[i]);
            self.starts.push(run_starts[i]);
        }
        &self.starts
    }

    /// Order `keys` by their high half, of which the low `bits` may be set:
    /// stable counting passes over its digits, lowest first. One scan
    /// counts every pass's digits; a pass whose digit every key shares is
    /// skipped.
    fn count_sort(&mut self, bits: u32) {
        let passes = bits.div_ceil(RADIX_MAX_DIGIT_BITS).max(1) as usize;
        let digit = bits.div_ceil(passes as u32);
        let buckets = 1usize << digit;
        let mask = buckets as u64 - 1;
        let n = self.keys.len();
        self.spare.clear();
        self.spare.resize(n, 0);
        self.counts.clear();
        self.counts.resize(buckets * passes, 0);
        for &key in &self.keys {
            let high = key >> u32::BITS;
            for pass in 0..passes {
                let d = ((high >> (pass as u32 * digit)) & mask) as usize;
                self.counts[pass * buckets + d] += 1;
            }
        }
        for (pass, counts) in self.counts.chunks_exact_mut(buckets).enumerate() {
            if counts.iter().any(|&c| c as usize == n) {
                continue;
            }
            // Each bucket's first slot: the count of every bucket before it.
            let mut before = 0u32;
            for count in counts.iter_mut() {
                let here = *count;
                *count = before;
                before += here;
            }
            let shift = u32::BITS + pass as u32 * digit;
            for &key in &self.keys {
                let slot = &mut counts[((key >> shift) & mask) as usize];
                self.spare[*slot as usize] = key;
                *slot += 1;
            }
            mem::swap(&mut self.keys, &mut self.spare);
        }
    }

    /// Bytes the buffers hold on to.
    fn capacity_bytes(&self) -> usize {
        (self.keys.capacity() + self.spare.capacity()) * size_of::<u64>()
            + (self.counts.capacity() + self.tfs.capacity()) * size_of::<u32>()
            + self.starts.capacity() * size_of::<usize>()
    }
}

/// Append one document's positions to `out` as run values: the first
/// position, then the gap to each next one. The same values a LEB128 run
/// holds, without the encoding.
fn push_run_values(out: &mut Vec<u32>, positions: &[u32]) {
    let mut prev = 0u32;
    for (i, &p) in positions.iter().enumerate() {
        debug_assert!(i == 0 || p > prev, "positions must be strictly increasing");
        out.push(p - prev);
        prev = p;
    }
}

/// Walks one input column's dictionary in term order, a chunk at a time.
struct TermChunks<'a> {
    fts: &'a FtsReader,
    /// The input's dictionary, fetched once rather than per chunk.
    dict_bytes: Bytes,
    column_id: u32,
    chunk: vec::IntoIter<(Vec<u8>, DictEntry)>,
    /// Last term of the latest chunk; the next chunk starts after it. Before
    /// the first chunk, the range's first key.
    resume: Vec<u8>,
    /// The first term past the range, if it ends before the dictionary.
    end: Option<Vec<u8>>,
    started: bool,
    done: bool,
}

impl<'a> TermChunks<'a> {
    /// A cursor over the column's terms from `start` (none: the first) up
    /// to but not including `end` (none: the last).
    fn new(
        fts: &'a FtsReader,
        dict_bytes: Bytes,
        column_id: u32,
        start: Option<Vec<u8>>,
        end: Option<Vec<u8>>,
    ) -> Self {
        Self {
            fts,
            dict_bytes,
            column_id,
            chunk: Vec::new().into_iter(),
            resume: start.unwrap_or_default(),
            end,
            started: false,
            done: false,
        }
    }

    fn next(&mut self) -> Result<Option<(Vec<u8>, DictEntry)>, FtsError> {
        loop {
            if let Some(entry) = self.chunk.next() {
                if self.end.as_ref().is_some_and(|end| entry.0 >= *end) {
                    self.done = true;
                    self.chunk = Vec::new().into_iter();
                    return Ok(None);
                }
                return Ok(Some(entry));
            }
            if self.done {
                return Ok(None);
            }
            let terms = self.fts.column_terms_from(
                &self.dict_bytes,
                self.column_id,
                &self.resume,
                TERMS_PER_CHUNK,
            )?;
            self.done = terms.len() < TERMS_PER_CHUNK;
            // A chunk starts at `resume` itself, which was already handed out.
            let skip_first =
                self.started && terms.first().is_some_and(|(term, _)| *term == self.resume);
            if let Some((last, _)) = terms.last() {
                self.resume = last.clone();
            }
            self.started = true;
            self.chunk = terms.into_iter();
            if skip_first {
                self.chunk.next();
            }
        }
    }
}

fn read_error(e: FtsError) -> BuildError {
    BuildError::Io(Error::other(format!("fts sorted merge: {e}")))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{LargeStringArray, RecordBatch};
    use arrow_schema::{DataType, Field, Schema};
    use bytes::Bytes;

    use super::*;
    use crate::{
        superfile::{
            SuperfileReader,
            builder::{BuilderOptions, FtsConfig, SuperfileBuilder},
        },
        test_helpers::decimal128_ids,
    };

    /// Rows in each remap of the charge test.
    const REMAP_ROWS: u32 = 300;
    /// Term bytes in the charge test's walked batch.
    const BATCH_TERM_BYTES: usize = 1_000;

    /// What the merge holds is charged while it is held and given back when it is dropped: the
    /// packed remaps, a walked batch and an encoded batch.
    #[test]
    fn what_the_merge_holds_is_charged_until_dropped() {
        let budget = ConnectionMemoryBudget::measured();
        let remap: Vec<Option<FtsDocId>> =
            (0..REMAP_ROWS).map(|n| Some(FtsDocId::new(n))).collect();
        let (packed, remaps_held) = packed_remaps([remap.as_slice(), &remap], Some(&budget));
        let remap_bytes: usize = packed.iter().map(|p| p.capacity() * size_of::<u32>()).sum();
        assert!(remap_bytes >= 2 * REMAP_ROWS as usize * size_of::<u32>());
        assert_eq!(budget.charged(), remap_bytes, "the remaps");
        drop(remaps_held);

        let mut batch = Batch {
            term_bytes: vec![0; BATCH_TERM_BYTES],
            ..Batch::default()
        };
        batch.charge(Some(&budget));
        assert_eq!(budget.charged(), batch.held_bytes(), "a walked batch");
        drop(batch);

        let merged = vec![Some(vec![0u8; BATCH_TERM_BYTES]), None];
        let encoded_held = charge_encoded(&merged, Vec::capacity, Some(&budget));
        assert_eq!(budget.charged(), BATCH_TERM_BYTES, "an encoded batch");
        drop(encoded_held);
        assert_eq!((budget.charged(), budget.used()), (0, 0), "all given back");
    }

    /// Inputs in the walk test, each holding a different stretch of terms
    /// with some shared by all.
    const INPUTS: u64 = 5;
    /// Documents per input.
    const DOCS: u64 = 400;

    fn input(n: u64) -> SuperfileReader {
        let schema = Arc::new(Schema::new(vec![
            Field::new("doc_id", DataType::Decimal128(38, 0), false),
            Field::new("title", DataType::LargeUtf8, false),
        ]));
        let opts = BuilderOptions::new(
            Arc::clone(&schema),
            "doc_id",
            vec![FtsConfig::new("title")],
            vec![],
        );
        let mut builder = SuperfileBuilder::new(opts).expect("builder");
        let ids: Vec<u64> = (n * DOCS..(n + 1) * DOCS).collect();
        let titles: Vec<String> = ids
            .iter()
            .map(|&i| format!("shared w{} w{} own{n}x{}", i % 97, (i * 7) % 211, i % 13))
            .collect();
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(decimal128_ids(ids)),
                Arc::new(LargeStringArray::from(titles)),
            ],
        )
        .expect("batch");
        builder.add_batch(&batch, &[]).expect("add_batch");
        SuperfileReader::open(Bytes::from(builder.finish().expect("finish"))).expect("open")
    }

    /// Every term of a walk, in order, with the inputs that hold it.
    fn walked(
        readers: &[&FtsReader],
        dicts: &[Bytes],
        start: Option<Vec<u8>>,
        end: Option<Vec<u8>>,
    ) -> Vec<(Vec<u8>, Vec<usize>)> {
        let mut out = Vec::new();
        walk_range(readers, dicts, 0, start, end, |batch| {
            for term in &batch.terms {
                out.push((
                    batch.term_bytes[term.term.clone()].to_vec(),
                    batch.inputs[term.inputs.clone()]
                        .iter()
                        .map(|(i, _)| *i)
                        .collect(),
                ));
            }
            true
        })
        .expect("walk");
        out
    }

    /// A counting-pass threshold below the merge's, so cases of a few
    /// dozen postings reach the counting passes too.
    const SMALL_RADIX_MIN: usize = 8;

    /// Sort scrambled postings with `RADIX_MIN` as the counting-pass
    /// threshold and check the result against a comparison sort: on both
    /// sides of the threshold, over doc-id spans of every width, at the top
    /// of the id range, and over ids whose low digits every posting shares.
    fn check_sort_against_a_comparison_sort<const RADIX_MIN: usize>() {
        /// Most postings a case sorts: past the merge's threshold, and
        /// enough for two counting passes.
        const MOST: usize = 3_000;
        /// Steps the scrambled order through the postings; prime and
        /// larger than every case, so it visits each posting once.
        const SCRAMBLE: usize = 7_919;
        let mut scratch = SortScratch::default();
        let spans: [(u32, u32); 5] = [
            (0, 1),
            (7, 3),
            (1 << 20, 4_096),
            (5, 2_654_435),
            (u32::MAX - 4 * MOST as u32, 3),
        ];
        for n in [
            1,
            2,
            RADIX_MIN - 1,
            RADIX_MIN,
            RADIX_MIN + 1,
            RADIX_MIN_POSTINGS - 1,
            RADIX_MIN_POSTINGS,
            MOST,
        ] {
            for (base, stride) in spans {
                let docs: Vec<u32> = (0..n as u32)
                    .map(|i| base.wrapping_add(i.wrapping_mul(stride)))
                    .collect();
                let mut postings: Vec<(u32, u32)> = (0..n)
                    .map(|i| (docs[(i * SCRAMBLE) % n], 1 + (i as u32 % 5)))
                    .collect();
                let run_starts: Vec<usize> = (0..n).map(|i| i * 3).collect();
                let mut expected: Vec<(u32, u32, usize)> = postings
                    .iter()
                    .zip(&run_starts)
                    .map(|(&(d, tf), &s)| (d, tf, s))
                    .collect();
                expected.sort_unstable_by_key(|e| e.0);
                let starts = scratch
                    .sort::<RADIX_MIN>(&mut postings, &run_starts)
                    .to_vec();
                let got: Vec<(u32, u32, usize)> = postings
                    .iter()
                    .zip(&starts)
                    .map(|(&(d, tf), &s)| (d, tf, s))
                    .collect();
                assert_eq!(
                    got, expected,
                    "{n} postings from {base} by {stride}, counting from {RADIX_MIN}"
                );
            }
        }
    }

    /// Sorting a term's postings orders them by doc id, each with its tf
    /// and run start beside it, exactly as a comparison sort does: at the
    /// threshold the merge uses, and at a small one that sends inputs the
    /// merge would compare through the counting passes instead.
    #[test]
    fn sorting_postings_matches_a_comparison_sort() {
        check_sort_against_a_comparison_sort::<RADIX_MIN_POSTINGS>();
        check_sort_against_a_comparison_sort::<SMALL_RADIX_MIN>();
    }

    /// A worker's buffers stay charged at their high-water after a short
    /// term, and a term that grew them past what is kept drops them and
    /// their charge when it settles.
    #[test]
    fn a_long_term_gives_its_buffers_and_their_charge_back_when_it_settles() {
        let budget = ConnectionMemoryBudget::measured();
        let mut work = TermWork::new(Some(&budget));
        work.postings
            .reserve(KEEP_WORK_BYTES / size_of::<(u32, u32)>() / 2);
        work.settle();
        let kept = work.capacity_bytes();
        assert!(kept > 0 && kept <= KEEP_WORK_BYTES, "premise: a short term");
        assert_eq!(budget.used(), kept, "a short term's buffers stay charged");
        work.postings.reserve(KEEP_WORK_BYTES);
        work.held.at_least(work.capacity_bytes());
        work.settle();
        assert_eq!(
            work.capacity_bytes(),
            0,
            "a long term's buffers are dropped"
        );
        assert_eq!(budget.used(), 0, "and their charge with them");
    }

    /// The ranges a column is walked in cover its terms once each, in
    /// order: their walks, one after another, are the one walk.
    #[test]
    fn a_walk_in_ranges_is_the_whole_walk_in_order() {
        let inputs: Vec<SuperfileReader> = (0..INPUTS).map(input).collect();
        let readers: Vec<&FtsReader> = inputs.iter().map(|r| r.fts().expect("fts")).collect();
        let dicts: Vec<Bytes> = readers
            .iter()
            .map(|f| f.dict_bytes().expect("dict"))
            .collect();
        let ranges = walk_ranges(&readers, &dicts, 0).expect("ranges");
        assert_eq!(
            ranges.len(),
            WALK_RANGES,
            "a column past the floor is split"
        );
        for pair in ranges.windows(2) {
            assert_eq!(
                pair[0].1, pair[1].0,
                "each range starts where the last ends"
            );
            assert!(pair[1].0 > pair[0].0, "cut keys rise");
        }
        assert_eq!(
            (ranges[0].0.as_ref(), ranges[WALK_RANGES - 1].1.as_ref()),
            (None, None)
        );
        let whole = walked(&readers, &dicts, None, None);
        let pieced: Vec<_> = ranges
            .into_iter()
            .flat_map(|(start, end)| walked(&readers, &dicts, start, end))
            .collect();
        assert!(whole.len() > WALK_SPLIT_MIN_TERMS);
        assert_eq!(pieced, whole);
    }
}
