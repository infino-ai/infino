// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! Search on one field of a JSON column.
//!
//! A JSON column indexed with the `json_path` analyzer and keeping path
//! dictionaries holds each document once, as text. A field of it is a key
//! path, such as `.answer.comment`, and a search names it as the column's
//! name followed by the path: `response.answer.comment`. Every search that
//! takes a column takes such a name and treats the field as a text column
//! holding each row's text at the path ([`field_text`]), analyzed with the
//! standard tokenizer:
//!
//! - `bm25_search`, and through it `hybrid_search` and
//!   `bm25_search_fields`, rank by the field's own term frequencies,
//!   document frequencies, lengths and collection size, so a field ranks
//!   as it would were its values a column of their own;
//! - `bm25_search_prefix` ranks every word of the column with the prefix
//!   the same way;
//! - `token_match` and `exact_match` return the rows whose field matches
//!   the query, or whose field's text is the value.
//!
//! Where the numbers come from:
//!
//! - **Collection size and average length.** Each superfile's path
//!   dictionary counts, per path, the rows whose text has a word and their
//!   words ([`TextCounts`]). They are summed over every live superfile.
//! - **Document frequencies, term frequencies and lengths.** Read from the
//!   rows. The path index finds every row that holds the path and any of the
//!   query's words anywhere in its document, or a string at the path written
//!   with an escape, or a part its index left unread. Those rows' texts are
//!   read, the field's text taken from each, and its words counted. The
//!   query's words a row's field holds give the document frequencies, over
//!   every row and every live superfile, as a text column's do.
//!
//! As in a text column, a deleted row stays in the collection size and the
//! document frequencies until a merge drops it, and is never a hit. A field
//! is scored at the parameters the search passes, else the standard ones,
//! and ties are ordered by `_id`.
//!
//! The cost is the rows read: those holding the path and one of the query's
//! words. A word common across the documents reads many rows. A ranked
//! search of more than one word or phrase, a prefix's words among them,
//! reads them twice: once for the document frequencies its order waits on,
//! then to keep each superfile's best rows. Whatever it reads, a ranked
//! search keeps at most about `k` rows of each superfile.
//!
//! Not taken: fuzzy terms (`word~N`) and phrases with a slop, which are
//! refused.

use std::{collections::HashMap, mem::size_of, sync::Arc};

use arrow_array::{Array, ArrayRef, Decimal128Array, RecordBatch, cast::AsArray};
use arrow_schema::DataType;
use datafusion::error::Result as DfResult;
use rayon::ThreadPool;
use roaring::RoaringBitmap;
use tokio::sync::mpsc::Sender;

use crate::{
    memory::Reservation,
    runtime_bridge::run_on_pool,
    superfile::{
        SuperfileReader,
        format::fts::DOC_LENGTH_STORED_MAX,
        fts::{
            bm25::{self, Bm25Params},
            json_path::{
                JSON_PATH_TOKENIZER, MAX_DEPTH, PathStep, SEPARATOR, UNINDEXED_TERM, encode_path,
                escaped_term, exists_term,
            },
            reader::{BoolMode, ColumnLengthStats, QueryDict},
            tokenize::{Phrase, StandardTokenizer, Tokenizer},
        },
        id_space::{Admitted, FtsDocId},
        json_paths::{self, TextCounts, key_path, key_steps},
        json_values::field_text,
        reader::FieldWords,
    },
    supertable::{
        error::QueryError,
        handle::SupertableReader,
        manifest::{ManifestSnapshot, SuperfileEntry, SuperfileUri},
        query::{
            SuperfileHit,
            candidate::{CandidatePlan, CandidateScope, RankScope, TermMemos},
            dispatch,
            exec::common::{RowCheck, hit_output_schema, take_file_columns},
            fts::{MATCH_COLUMNS_CLOSED, NEGATION_ONLY_QUERY_MSG},
            prune::{PruneLeaf, select_superfiles},
        },
        schema::FieldId,
    },
};

/// Rows of JSON text read at once from one superfile.
const READ_ROWS: usize = 1024;

/// A field of a JSON column, as a search names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JsonField {
    /// The JSON column.
    pub(crate) column: String,
    pub(crate) column_id: FieldId,
    /// The field's keys, outermost first.
    pub(crate) keys: Vec<String>,
    /// The keys as the path index encodes them.
    pub(crate) path: String,
}

impl JsonField {
    /// The field `name` names: a JSON column that keeps path dictionaries,
    /// then a path of keys. `None` when `name` is a column of the table or
    /// starts with no such column. A name that starts with one but is no
    /// field of it, or whose column has no `json_path` index, is an error.
    pub(crate) fn resolve(
        manifest: &ManifestSnapshot,
        name: &str,
    ) -> Result<Option<Self>, QueryError> {
        if manifest.field_id(name).is_some() {
            return Ok(None);
        }
        let Some(column) = manifest
            .table_schema()
            .json_paths_columns()
            .into_iter()
            .map(|(column, _)| column)
            .filter(|column| {
                name.len() > column.len()
                    && name.starts_with(column.as_str())
                    && name.as_bytes()[column.len()] == b'.'
            })
            .max_by_key(String::len)
        else {
            return Ok(None);
        };
        let path = &name[column.len()..];
        let invalid = |why: &str| Err(QueryError::InvalidQuery(format!("'{name}': {why}")));
        let Some(keys) = key_steps(path) else {
            return invalid("a field is a path of keys into the JSON column, with no array step");
        };
        if key_path(keys.as_slice()) != path {
            return invalid("the path is not written as the path index writes it");
        }
        if keys.len() > MAX_DEPTH {
            return invalid(&format!(
                "a field is at most {MAX_DEPTH} keys deep, the depth the path index reads"
            ));
        }
        match manifest.try_fts_tokenizer_for(&column) {
            Some(tokenizer) if tokenizer.name() == JSON_PATH_TOKENIZER => {}
            _ => {
                return invalid(&format!(
                    "a field search needs the column '{column}' indexed with the \
                     {JSON_PATH_TOKENIZER} analyzer"
                ));
            }
        }
        let column_id = manifest
            .field_id(&column)
            .ok_or_else(|| QueryError::Internal(format!("'{column}' has no field id")))?;
        Ok(Some(Self {
            column_id,
            keys,
            path: path.to_owned(),
            column,
        }))
    }

    /// The path of any element of an array at the field.
    fn element_path(&self) -> String {
        let mut steps: Vec<PathStep<'_>> = self.keys.iter().map(|key| PathStep::Key(key)).collect();
        // `encode_path` spells every array step as any element, whatever
        // its position.
        steps.push(PathStep::At(0));
        encode_path(&steps)
    }

    /// The rows of a superfile whose field may hold any of `words`: rows
    /// holding the path and a word anywhere in the document (every row
    /// holding the path when `words` is empty), and the rows whose field's
    /// words the document's may not hold ([`Self::apart`]).
    fn candidates(&self, words: &[String]) -> CandidatePlan {
        let holding = self.any(vec![exists_term(&self.path)]);
        let anchored = match words.is_empty() {
            true => holding,
            false => CandidatePlan::And(vec![holding, self.any(sorted(words.to_vec()))]),
        };
        let digits = words
            .iter()
            .any(|word| word.bytes().any(|b| b.is_ascii_digit()));
        CandidatePlan::Or(vec![anchored, self.apart(digits)])
    }

    /// The rows whose field's words the document's words may not hold: a
    /// string at the field written with an escape (`"x\nbeta"` reads
    /// `nbeta` in the document), a part the index left unread and, when
    /// `digits`, an array at the field. A list of numbers written with no
    /// space, `[1,2,3]`, is one word of the document, `1,2,3`, and one word
    /// per item of the field.
    fn apart(&self, digits: bool) -> CandidatePlan {
        let mut terms = vec![
            escaped_term(&self.path),
            escaped_term(&self.element_path()),
            UNINDEXED_TERM.to_owned(),
        ];
        if digits {
            terms.push(exists_term(&self.element_path()));
        }
        self.any(sorted(terms))
    }

    /// The rows of the column holding any of `terms`.
    fn any(&self, terms: Vec<String>) -> CandidatePlan {
        CandidatePlan::TermsAny {
            column: self.column.clone(),
            field: Some(self.column_id),
            terms,
        }
    }
}

/// `terms` sorted, each once, as a term leaf takes them.
fn sorted(mut terms: Vec<String>) -> Vec<String> {
    terms.sort_unstable();
    terms.dedup();
    terms
}

/// A query on a field, its terms numbered.
#[derive(Debug, Default)]
struct FieldQuery {
    /// Every term a score is taken from: the musts, the shoulds and the
    /// members of the scored phrases, each once.
    terms: Vec<String>,
    musts: Vec<usize>,
    shoulds: Vec<usize>,
    must_phrases: Vec<Phrase<usize>>,
    should_phrases: Vec<Phrase<usize>>,
    negatives: Vec<String>,
    negative_phrases: Vec<Phrase<String>>,
    /// For an exact match, the value the field's text must equal.
    exact: Option<String>,
    /// Each term's number in `terms`.
    numbers: HashMap<String, usize>,
    /// By term number, the atoms ([`Self::atoms`]' order) the term is
    /// scored as on its own: a must, a should, or both.
    term_atoms: Vec<Vec<usize>>,
}

impl FieldQuery {
    /// `query` parsed as a text column with the standard tokenizer parses
    /// it, its bare words joined by `mode`.
    fn parse(query: &str, mode: BoolMode) -> Result<Self, QueryError> {
        let clauses = StandardTokenizer.parse(query).into_clauses(mode);
        if !(clauses.must_fuzzies.is_empty()
            && clauses.should_fuzzies.is_empty()
            && clauses.negative_fuzzies.is_empty())
        {
            return Err(QueryError::Unsupported(
                "a search on a JSON field takes no fuzzy term".to_owned(),
            ));
        }
        let sloppy = clauses
            .must_phrases
            .iter()
            .chain(&clauses.should_phrases)
            .chain(&clauses.negative_phrases)
            .any(|phrase| phrase.slop > 0);
        if sloppy {
            return Err(QueryError::Unsupported(
                "a search on a JSON field takes no phrase with a slop".to_owned(),
            ));
        }
        let mut q = Self::default();
        let mut numbered: HashMap<String, usize> = HashMap::new();
        let mut number = |term: &str| -> usize {
            if let Some(&at) = numbered.get(term) {
                return at;
            }
            q.terms.push(term.to_owned());
            numbered.insert(term.to_owned(), q.terms.len() - 1);
            q.terms.len() - 1
        };
        let musts: Vec<usize> = clauses.musts.iter().map(|t| number(t.as_ref())).collect();
        let shoulds: Vec<usize> = clauses.shoulds.iter().map(|t| number(t.as_ref())).collect();
        let must_phrases: Vec<Phrase<usize>> = clauses
            .must_phrases
            .iter()
            .map(|p| p.map(|t| number(t.as_ref())))
            .collect();
        let should_phrases: Vec<Phrase<usize>> = clauses
            .should_phrases
            .iter()
            .map(|p| p.map(|t| number(t.as_ref())))
            .collect();
        q.musts = musts;
        q.shoulds = shoulds;
        q.must_phrases = must_phrases;
        q.should_phrases = should_phrases;
        q.negatives = clauses.negatives.iter().map(|t| t.to_string()).collect();
        q.negative_phrases = clauses
            .negative_phrases
            .iter()
            .map(|p| p.map(|t| t.to_string()))
            .collect();
        Ok(q.numbered())
    }

    /// `self` with its terms' numbers and atoms filled in.
    fn numbered(mut self) -> Self {
        self.numbers = self
            .terms
            .iter()
            .enumerate()
            .map(|(t, term)| (term.clone(), t))
            .collect();
        let mut term_atoms = vec![Vec::new(); self.terms.len()];
        for (atom, &t) in self.musts.iter().enumerate() {
            term_atoms[t].push(atom);
        }
        let shoulds_at = self.musts.len() + self.must_phrases.len();
        for (i, &t) in self.shoulds.iter().enumerate() {
            term_atoms[t].push(shoulds_at + i);
        }
        self.term_atoms = term_atoms;
        self
    }

    /// `query` as a search parses it; `None` when it holds no word at all.
    /// A query of negations only is refused, as a column's search refuses
    /// it: there is nothing to anchor its rows.
    fn searched(query: &str, mode: BoolMode) -> Result<Option<Self>, QueryError> {
        let query = Self::parse(query, mode)?;
        if query.has_positives() {
            return Ok(Some(query));
        }
        match query.has_negatives() {
            true => Err(QueryError::InvalidQuery(NEGATION_ONLY_QUERY_MSG.to_owned())),
            false => Ok(None),
        }
    }

    /// An exact match of `value`: the rows whose field's text is `value`,
    /// as `exact_match` matches a column's stored value.
    fn exact(value: &str) -> Self {
        let mut terms: Vec<String> = Vec::new();
        StandardTokenizer.tokenize_each_inline(value, |word| terms.push(word.to_owned()));
        Self {
            terms: sorted(terms),
            exact: Some(value.to_owned()),
            ..Self::default()
        }
        .numbered()
    }

    fn has_musts(&self) -> bool {
        !self.musts.is_empty() || !self.must_phrases.is_empty()
    }

    fn has_positives(&self) -> bool {
        self.has_musts() || !self.shoulds.is_empty() || !self.should_phrases.is_empty()
    }

    fn has_negatives(&self) -> bool {
        !self.negatives.is_empty() || !self.negative_phrases.is_empty()
    }

    /// One field text read against the query.
    fn read(&self, text: &str) -> FieldRead {
        let mut words: Vec<String> = Vec::new();
        StandardTokenizer.tokenize_each_inline(text, |word| words.push(word.to_owned()));
        let mut at: HashMap<&str, Vec<u32>> = HashMap::new();
        for (position, word) in words.iter().enumerate() {
            at.entry(word.as_str())
                .or_default()
                .push(u32::try_from(position).unwrap_or(u32::MAX));
        }
        let tf = |term: &str| at.get(term).map_or(0, |p| p.len() as u32);
        let phrase_tf = |terms: &[&str], offsets: &[u32]| -> u32 {
            let Some(anchors) = terms.first().and_then(|t| at.get(t)) else {
                return 0;
            };
            anchors
                .iter()
                .filter(|&&anchor| {
                    terms.iter().zip(offsets).skip(1).all(|(term, &offset)| {
                        anchor.checked_add(offset).is_some_and(|want| {
                            at.get(term).is_some_and(|p| p.binary_search(&want).is_ok())
                        })
                    })
                })
                .count() as u32
        };
        let numbered_tf = |phrase: &Phrase<usize>| {
            let terms: Vec<&str> = phrase
                .terms
                .iter()
                .map(|&t| self.terms[t].as_str())
                .collect();
            phrase_tf(&terms, phrase.offsets())
        };
        let excluded = self.negatives.iter().any(|t| tf(t) > 0)
            || self.negative_phrases.iter().any(|phrase| {
                let terms: Vec<&str> = phrase.terms.iter().map(String::as_str).collect();
                phrase_tf(&terms, phrase.offsets()) > 0
            });
        FieldRead {
            words: words.len() as u64,
            tfs: self.term_tfs(&at),
            must_phrases: self.must_phrases.iter().map(numbered_tf).collect(),
            should_phrases: self.should_phrases.iter().map(numbered_tf).collect(),
            excluded,
            equals: self.exact.as_deref() == Some(text),
        }
    }

    /// Each of the query's terms that `at` (a text's words and their
    /// positions) holds, by number, with its frequency.
    fn term_tfs(&self, at: &HashMap<&str, Vec<u32>>) -> Vec<(usize, u32)> {
        let mut tfs: Vec<(usize, u32)> = at
            .iter()
            .filter_map(|(word, positions)| {
                let tf = u32::try_from(positions.len()).unwrap_or(u32::MAX);
                self.numbers.get(*word).map(|&t| (t, tf))
            })
            .collect();
        tfs.sort_unstable();
        tfs
    }

    /// Whether a row whose field read as `read` is a match.
    fn matches(&self, read: &FieldRead) -> bool {
        if self.exact.is_some() {
            return read.equals;
        }
        if read.excluded {
            return false;
        }
        if self.musts.iter().any(|&t| read.tf(t) == 0) || read.must_phrases.contains(&0) {
            return false;
        }
        self.has_musts()
            || self.shoulds.iter().any(|&t| read.tf(t) > 0)
            || read.should_phrases.iter().any(|&tf| tf > 0)
    }

    /// The atoms a row is scored by, in the order their parts are summed:
    /// the must terms, the must phrases, the should terms, the should
    /// phrases.
    fn atoms(&self) -> usize {
        self.musts.len() + self.must_phrases.len() + self.shoulds.len() + self.should_phrases.len()
    }

    /// The atoms `read` holds, in [`Self::atoms`]' order, each with its
    /// frequency. A prefix's query has an atom per word, and a row holds
    /// few of them, so only those it holds are listed.
    fn atom_tfs(&self, read: &FieldRead) -> Vec<(usize, u32)> {
        let mut tfs: Vec<(usize, u32)> = read
            .tfs
            .iter()
            .flat_map(|&(t, tf)| self.term_atoms[t].iter().map(move |&atom| (atom, tf)))
            .collect();
        let must_phrases_at = self.musts.len();
        let should_phrases_at = must_phrases_at + self.must_phrases.len() + self.shoulds.len();
        let phrases = read
            .must_phrases
            .iter()
            .enumerate()
            .map(|(i, &tf)| (must_phrases_at + i, tf))
            .chain(
                read.should_phrases
                    .iter()
                    .enumerate()
                    .map(|(i, &tf)| (should_phrases_at + i, tf)),
            );
        tfs.extend(phrases.filter(|&(_, tf)| tf > 0));
        tfs.sort_unstable();
        tfs
    }

    /// Each atom's idf, in [`Self::atoms`]' order, from each term's `idf`:
    /// a phrase's is the sum of its members'.
    fn atom_idfs(&self, idf: &[f32]) -> Vec<f32> {
        let phrase_idf =
            |phrase: &Phrase<usize>| -> f32 { phrase.terms.iter().map(|&t| idf[t]).sum() };
        self.musts
            .iter()
            .map(|&t| idf[t])
            .chain(self.must_phrases.iter().map(phrase_idf))
            .chain(self.shoulds.iter().map(|&t| idf[t]))
            .chain(self.should_phrases.iter().map(phrase_idf))
            .collect()
    }
}

/// A matching row's score from the atoms it holds, `tfs`
/// ([`FieldQuery::atom_tfs`]): each adds `idf · tf / (tf + norm)`.
fn score(idfs: &[f32], tfs: &[(usize, u32)], norm: f32) -> f32 {
    let mut score = 0.0f32;
    for &(atom, tf) in tfs {
        score += idfs[atom] * tf as f32 / (tf as f32 + norm);
    }
    score
}

/// The length a text column stores and scores a row read as `read` at.
fn stored_len(read: &FieldRead) -> u32 {
    let words = u32::try_from(read.words)
        .unwrap_or(u32::MAX)
        .min(DOC_LENGTH_STORED_MAX);
    bm25::stored_len(words)
}

/// A row's field text, read against a query.
#[derive(Debug, Clone, PartialEq, Eq)]
struct FieldRead {
    /// The field's words.
    words: u64,
    /// Each scored term the text holds, by number, with its frequency.
    tfs: Vec<(usize, u32)>,
    /// Each must phrase's frequency.
    must_phrases: Vec<u32>,
    /// Each should phrase's frequency.
    should_phrases: Vec<u32>,
    /// Whether it holds a negated term or phrase.
    excluded: bool,
    /// For an exact match, whether the text is the value.
    equals: bool,
}

impl FieldRead {
    /// The frequency of term `t`.
    fn tf(&self, t: usize) -> u32 {
        self.tfs
            .binary_search_by_key(&t, |&(term, _)| term)
            .map_or(0, |at| self.tfs[at].1)
    }
}

/// What a field search keeps of the rows that match.
#[derive(Debug, Clone)]
enum Keep {
    /// Every matching row, unranked.
    Rows,
    /// No row: a read only for the rows whose field has words and each
    /// term's document frequency.
    Counts,
    /// A query of one atom, whose idf is not known yet: each superfile's
    /// `k` best rows, by `tf / (tf + norm)` at the table's average field
    /// length `avgdl`, the order its score gives them whatever the idf
    /// ([`Kept::cut`]).
    OneAtom {
        k: usize,
        avgdl: f32,
        params: Bm25Params,
    },
    /// Each superfile's `k` best rows by their score at the atoms' idfs
    /// `idfs`, then by `_id`, the order the search returns them in.
    Scored {
        k: usize,
        avgdl: f32,
        params: Bm25Params,
        idfs: Arc<[f32]>,
    },
}

impl Keep {
    /// Whether rows are kept to rank, and so with their `_id`.
    fn ranked(&self) -> bool {
        matches!(self, Self::OneAtom { .. } | Self::Scored { .. })
    }
}

/// Rows a ranked search keeps of a superfile before it cuts them to the
/// best `k`, unless `k` is larger.
const KEPT_ROWS: usize = 4096;

/// The relative margin a one-atom cut keeps below its `k`-th key, so that
/// float rounding in the score never drops a row the score would place in
/// the top `k`.
const CUT_MARGIN: f32 = 1e-4;

/// The rows of one superfile a field search keeps: their row numbers and,
/// to rank, their `_id`s and what they are ranked by ([`Keep`]).
#[derive(Debug, Default)]
struct Kept {
    rows: Vec<u32>,
    /// Ranked: each row's `_id`.
    ids: Vec<i128>,
    /// One atom: each row's stored length.
    lens: Vec<u32>,
    /// One atom: each row's frequency of the atom.
    tfs: Vec<u32>,
    /// Scored: each row's score.
    scores: Vec<f32>,
    /// Rows at the front of `rows` the search's row check has passed.
    checked: usize,
    /// Matching rows that passed the check, cut or not.
    matched: u64,
}

impl Kept {
    fn len(&self) -> usize {
        self.rows.len()
    }

    /// Bytes held.
    fn bytes(&self) -> usize {
        (self.rows.capacity() + self.lens.capacity() + self.tfs.capacity()) * size_of::<u32>()
            + self.ids.capacity() * size_of::<i128>()
            + self.scores.capacity() * size_of::<f32>()
    }

    /// Keep `row`, with `_id` `id` when ranked, whose field read as `read`,
    /// as `keep` keeps it.
    fn push(
        &mut self,
        row: u32,
        id: Option<i128>,
        read: &FieldRead,
        query: &FieldQuery,
        keep: &Keep,
    ) {
        match keep {
            Keep::Counts => return,
            Keep::Rows => {}
            Keep::OneAtom { .. } => {
                self.lens.push(stored_len(read));
                let tf = query.atom_tfs(read).first().map_or(0, |&(_, tf)| tf);
                self.tfs.push(tf);
            }
            Keep::Scored {
                avgdl,
                params,
                idfs,
                ..
            } => {
                let norm = params.dl_norm_k1(stored_len(read), *avgdl);
                self.scores.push(score(idfs, &query.atom_tfs(read), norm));
            }
        }
        self.rows.push(row);
        self.ids.extend(id);
    }

    /// Keep, of the rows not yet checked, those `check` passes.
    async fn check(
        &mut self,
        check: Option<&RowCheck>,
        r: &Arc<SuperfileReader>,
    ) -> Result<(), QueryError> {
        if self.checked == self.len() {
            return Ok(());
        }
        let Some(check) = check else {
            self.matched += (self.len() - self.checked) as u64;
            self.checked = self.len();
            return Ok(());
        };
        let pending: RoaringBitmap = self.rows[self.checked..].iter().copied().collect();
        let passed = check.keep(r, &pending).await?;
        self.matched += passed.len();
        let checked = self.checked;
        let keep: Vec<bool> = (0..self.len())
            .map(|i| i < checked || passed.contains(self.rows[i]))
            .collect();
        self.retain(&keep);
        self.checked = self.len();
        Ok(())
    }

    /// Keep the rows whose index `keep` marks, in their order.
    fn retain(&mut self, keep: &[bool]) {
        retain_marked(&mut self.rows, keep);
        retain_marked(&mut self.ids, keep);
        retain_marked(&mut self.lens, keep);
        retain_marked(&mut self.tfs, keep);
        retain_marked(&mut self.scores, keep);
    }

    /// Cut a ranked search's rows, every one checked, to those that may
    /// place in its top `k` ([`Keep`]).
    fn cut(&mut self, keep: &Keep) {
        debug_assert_eq!(self.checked, self.len());
        let marks = match keep {
            Keep::OneAtom { k, avgdl, params } => self.best_of_one_atom(*k, *avgdl, params),
            Keep::Scored { k, .. } => self.best_scored(*k),
            Keep::Rows | Keep::Counts => None,
        };
        let Some(marks) = marks else {
            return;
        };
        self.retain(&marks);
        self.checked = self.len();
        let room = self.len().max(KEPT_ROWS);
        self.rows.shrink_to(room);
        self.ids.shrink_to(room);
        self.lens.shrink_to(room);
        self.tfs.shrink_to(room);
        self.scores.shrink_to(room);
    }

    /// Of a one-atom search's rows, those that may place in its top `k`:
    /// every row whose key `tf / (tf + norm)` is within [`CUT_MARGIN`] of
    /// the `k`-th best, and of the rows with one frequency and one length,
    /// which score the same whatever the idf and so order by `_id`, only
    /// the first `k`. `None` when every row may.
    fn best_of_one_atom(&self, k: usize, avgdl: f32, params: &Bm25Params) -> Option<Vec<bool>> {
        if self.len() <= k {
            return None;
        }
        if k == 0 {
            return Some(vec![false; self.len()]);
        }
        let keys: Vec<f32> = (0..self.len())
            .map(|i| {
                let tf = self.tfs[i] as f32;
                tf / (tf + params.dl_norm_k1(self.lens[i], avgdl))
            })
            .collect();
        let mut sorted = keys.clone();
        let (_, &mut kth, _) = sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
        let floor = kth * (1.0 - CUT_MARGIN);
        let mut near: Vec<usize> = (0..self.len()).filter(|&i| keys[i] >= floor).collect();
        near.sort_unstable_by_key(|&i| (self.tfs[i], self.lens[i], self.ids[i]));
        let mut marks = vec![false; self.len()];
        let mut group = None;
        let mut taken = 0;
        for i in near {
            let at = (self.tfs[i], self.lens[i]);
            if group != Some(at) {
                group = Some(at);
                taken = 0;
            }
            if taken < k {
                marks[i] = true;
                taken += 1;
            }
        }
        Some(marks)
    }

    /// Of a scored search's rows, its `k` best by score, then `_id`.
    /// `None` when every row is.
    fn best_scored(&self, k: usize) -> Option<Vec<bool>> {
        if self.len() <= k {
            return None;
        }
        let mut marks = vec![false; self.len()];
        if k > 0 {
            let mut order: Vec<usize> = (0..self.len()).collect();
            order.select_nth_unstable_by(k - 1, |&a, &b| {
                self.scores[b]
                    .total_cmp(&self.scores[a])
                    .then(self.ids[a].cmp(&self.ids[b]))
            });
            for &i in &order[..k] {
                marks[i] = true;
            }
        }
        Some(marks)
    }
}

/// Keep the values of `values` whose index `keep` marks, in their order;
/// an empty `values` (one a search does not keep) stays empty.
fn retain_marked<T: Copy>(values: &mut Vec<T>, keep: &[bool]) {
    if values.is_empty() {
        return;
    }
    let mut to = 0;
    for (i, _) in keep.iter().enumerate().filter(|(_, keep)| **keep) {
        values[to] = values[i];
        to += 1;
    }
    values.truncate(to);
}

/// What one superfile gave a field search.
struct FileRead {
    entry: Arc<SuperfileEntry>,
    /// Rows read whose field has a word.
    texts: u64,
    /// Each scored term's document frequency among the rows read.
    df: Vec<u64>,
    /// The rows that match, may be hits and pass the search's check, as
    /// [`Keep`] keeps them.
    kept: Kept,
    /// The budget held for `kept`, for as long as the search holds it.
    _held: Reservation,
}

impl FileRead {
    /// The rows kept, as a set.
    fn rows(&self) -> RoaringBitmap {
        self.kept.rows.iter().copied().collect()
    }
}

/// Grow or shrink `held` to `bytes`.
fn hold(held: &mut Reservation, bytes: usize) -> Result<(), QueryError> {
    match bytes.checked_sub(held.size()) {
        Some(0) => Ok(()),
        Some(more) => held.try_grow(more).map_err(|over| {
            QueryError::OverBudget(format!(
                "while keeping a JSON field search's matching rows, {over}"
            ))
        }),
        None => {
            held.shrink(held.size() - bytes);
            Ok(())
        }
    }
}

impl SupertableReader {
    /// The `k` best rows for `query` on `field`, ranked by BM25 over the
    /// field (see the module docs), and with `exact_count` how many rows
    /// match. Within `scope` and passing `check` when given, deleted rows
    /// left out.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn bm25_field_search(
        &self,
        field: JsonField,
        query: &str,
        k: usize,
        mode: BoolMode,
        params: Option<Bm25Params>,
        scope: Option<&RankScope>,
        check: Option<Arc<RowCheck>>,
        exact_count: bool,
    ) -> Result<(Vec<SuperfileHit>, u64), QueryError> {
        let Some(query) = FieldQuery::searched(query, mode)? else {
            return Ok((Vec::new(), 0));
        };
        self.bm25_field_ranked(field, query, k, params, scope, check, exact_count)
            .await
    }

    /// The `k` best rows for `prefix` on `field`: every word starting with
    /// `prefix` that the column's term index holds or that a field read
    /// apart from the index holds ([`Self::field_words_apart`]), ranked as
    /// one OR query over the field, as `bm25_search_prefix` ranks a column.
    /// The index's words are the column's, so some may be in no row's
    /// field; those match nothing and add nothing.
    pub(crate) async fn bm25_field_prefix(
        &self,
        field: JsonField,
        prefix: &str,
        k: usize,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        let prefix = prefix.to_ascii_lowercase();
        let prefix_leaf = PruneLeaf::Prefix {
            column: field.column.clone(),
            prefix: prefix.clone().into_bytes(),
        };
        let kept = self
            .select_scored(&field.column, &prefix_leaf, None)
            .await?;
        // A path term starts with the separator, which no word does.
        let mut terms: Vec<String> = self
            .expand_prefix(&field.column, &prefix_leaf, kept)
            .await?
            .into_iter()
            .filter(|term| !term.starts_with(SEPARATOR))
            .collect();
        terms.extend(self.field_words_apart(&field, &prefix).await?);
        let terms = sorted(terms);
        if terms.is_empty() {
            return Ok(Vec::new());
        }
        let query = FieldQuery {
            shoulds: (0..terms.len()).collect(),
            terms,
            ..FieldQuery::default()
        }
        .numbered();
        let (hits, _) = self
            .bm25_field_ranked(field, query, k, None, None, None, false)
            .await?;
        Ok(hits)
    }

    /// The words starting with `prefix` of the field's texts the column's
    /// words may not hold: those of the rows [`JsonField::apart`] names.
    async fn field_words_apart(
        &self,
        field: &JsonField,
        prefix: &str,
    ) -> Result<Vec<String>, QueryError> {
        let words_with_digits = prefix.is_empty() || prefix.bytes().any(|b| b.is_ascii_digit());
        let plan = Arc::new(field.apart(words_with_digits));
        let manifest = Arc::clone(self.manifest());
        let stored = manifest.stored_schema();
        let out_schema =
            hit_output_schema(&stored, &[field.column.as_str()]).map_err(QueryError::DataFusion)?;
        let superfiles = self.field_superfiles(field).await?;
        let units: Vec<_> = superfiles.into_iter().map(|entry| (entry, ())).collect();
        let field = Arc::new(field.clone());
        let prefix: Arc<str> = Arc::from(prefix);
        let op_stats = self.op_stats.clone();
        let words = dispatch::fanout_with(
            self,
            units,
            false,
            self.open_intent(),
            move |r, _entry, _tombstones, _now, ()| {
                let manifest = Arc::clone(&manifest);
                let field = Arc::clone(&field);
                let plan = Arc::clone(&plan);
                let out_schema = Arc::clone(&out_schema);
                let prefix = Arc::clone(&prefix);
                let op_stats = op_stats.clone();
                async move {
                    let pool: &ThreadPool = &manifest.options.reader_pool;
                    let (candidates, _) = plan
                        .evaluate(&r, Some(pool), &TermMemos::new(), &QueryDict::default())
                        .await?;
                    let Some(candidates) = candidates else {
                        return Ok(Vec::new());
                    };
                    let budget = Arc::clone(&manifest.options.connection_memory_budget);
                    let mut words: Vec<String> = Vec::new();
                    let mut rows = candidates.iter();
                    loop {
                        let chunk: Vec<u32> = rows.by_ref().take(READ_ROWS).collect();
                        if chunk.is_empty() {
                            break;
                        }
                        let batch = take_file_columns(
                            &manifest,
                            &r,
                            chunk,
                            &[field.column.as_str()],
                            &out_schema,
                            &op_stats,
                        )
                        .await
                        .map_err(QueryError::DataFusion)?;
                        let _held =
                            budget
                                .try_reserve(batch.get_array_memory_size())
                                .map_err(|over| {
                                    QueryError::OverBudget(format!(
                                        "while reading a JSON field's text, {over}"
                                    ))
                                })?;
                        let column = Arc::clone(batch.column(0));
                        let field = Arc::clone(&field);
                        let prefix = Arc::clone(&prefix);
                        let found = run_on_pool(Some(pool), "JSON field words", move || {
                            field_words(&column, &field, &prefix)
                        })
                        .await
                        .map_err(QueryError::internal)??;
                        words.extend(found);
                        words = sorted(words);
                    }
                    Ok(words)
                }
            },
        )
        .await?;
        Ok(words.into_iter().flatten().collect())
    }

    /// Every live superfile that indexes `field`'s column: the collection
    /// size and the document frequencies are the whole table's.
    async fn field_superfiles(
        &self,
        field: &JsonField,
    ) -> Result<Vec<Arc<SuperfileEntry>>, QueryError> {
        let mut superfiles = select_superfiles(self.manifest().as_ref(), &[]).await?;
        superfiles.retain(|entry| entry.holds_fts_column(field.column_id));
        Ok(superfiles)
    }

    /// Each of `superfiles`' path dictionary's count of `field`'s words, in
    /// their order. A superfile whose dictionary is of another version does
    /// not count them, and is refused.
    async fn field_counts(
        &self,
        field: &JsonField,
        superfiles: &[Arc<SuperfileEntry>],
    ) -> Result<Vec<Option<TextCounts>>, QueryError> {
        let units: Vec<_> = superfiles
            .iter()
            .map(|entry| (Arc::clone(entry), ()))
            .collect();
        let field_id = field.column_id.0;
        let path: Arc<str> = Arc::from(field.path.as_str());
        let words = dispatch::fanout_with(
            self,
            units,
            false,
            self.open_intent(),
            move |r, entry, _tombstones, _now, ()| {
                let path = Arc::clone(&path);
                async move { Ok((entry, r.json_field_words(field_id, &path).await?)) }
            },
        )
        .await?;
        let by_uri: HashMap<SuperfileUri, FieldWords> = words
            .into_iter()
            .map(|(entry, words)| (entry.uri, words))
            .collect();
        superfiles
            .iter()
            .map(|entry| match by_uri.get(&entry.uri) {
                Some(FieldWords::Counted(counts)) => Ok(Some(*counts)),
                Some(FieldWords::NoDictionary) => Ok(None),
                Some(FieldWords::OtherVersion(version)) => Err(QueryError::Unsupported(format!(
                    "a search on the JSON field '{}{}' ranks by the words a version {} path \
                     dictionary counts, and superfile {:?} keeps a version {version} one; a \
                     merge rewrites it",
                    field.column,
                    field.path,
                    json_paths::VERSION,
                    entry.uri,
                ))),
                Some(FieldWords::Unlisted) => Err(QueryError::Unsupported(format!(
                    "a search on the JSON field '{}{}' ranks by the words each superfile's \
                     path dictionary counts, and superfile {:?} lists only the column's paths \
                     held by the most rows, not this one",
                    field.column, field.path, entry.uri,
                ))),
                None => Err(QueryError::Internal(format!(
                    "no path dictionary read for superfile {:?}",
                    entry.uri
                ))),
            })
            .collect()
    }

    /// The `k` best rows for a parsed `query` on `field`; see
    /// [`Self::bm25_field_search`].
    #[allow(clippy::too_many_arguments)]
    async fn bm25_field_ranked(
        &self,
        field: JsonField,
        query: FieldQuery,
        k: usize,
        params: Option<Bm25Params>,
        scope: Option<&RankScope>,
        check: Option<Arc<RowCheck>>,
        exact_count: bool,
    ) -> Result<(Vec<SuperfileHit>, u64), QueryError> {
        let params = params.unwrap_or_default();
        let superfiles = self.field_superfiles(&field).await?;
        let counts = self.field_counts(&field, &superfiles).await?;
        let mut total = TextCounts::default();
        for counted in counts.iter().flatten() {
            total.rows += counted.rows;
            total.words += counted.words;
        }
        // No row has words at the field, unless a superfile keeps no
        // dictionary to say so: that one is read, and refused below if it
        // holds the field's words.
        if total.rows == 0 && counts.iter().all(Option::is_some) {
            return Ok((Vec::new(), 0));
        }
        // The average length a text column of these rows would score at.
        let corpus = ColumnLengthStats {
            total_tokens: total.words,
            n_scored_docs: total.rows,
        };
        let avgdl = bm25::stored_avgdl(corpus.avgdl());
        let scoring = Arc::new(query);
        let atoms = scoring.atoms();
        // One atom's rows order by `tf / (tf + norm)` whatever its idf, so
        // one read counts the rows and keeps the best of them. More atoms'
        // order waits on every term's document frequency: a first read
        // counts them, and a second keeps each superfile's best rows by
        // score.
        let (first, first_scope, first_check) = match atoms {
            1 => (Keep::OneAtom { k, avgdl, params }, scope, check.clone()),
            _ => (Keep::Counts, None, None),
        };
        let reads = self
            .read_field(
                &field,
                superfiles.clone(),
                Arc::clone(&scoring),
                first_scope,
                first_check,
                first,
            )
            .await?;
        // A row whose field has words is counted by its file's dictionary;
        // more of them than it counts means the dictionary and the rows
        // disagree, and no statistic taken from it can be trusted.
        for (read, counted) in reads.iter().zip(&counts) {
            match counted {
                Some(counted) if read.texts > counted.rows => {
                    return Err(QueryError::Internal(format!(
                        "superfile {:?} holds {} rows with words at the JSON field, but its \
                         path dictionary counts {}",
                        read.entry.uri, read.texts, counted.rows,
                    )));
                }
                None if read.texts > 0 => {
                    return Err(QueryError::Unsupported(format!(
                        "a search on the JSON field '{}{}' ranks by the words each superfile's \
                         path dictionary counts, and superfile {:?} holds the field's words but \
                         keeps no path dictionary for '{}'; a merge rewrites it",
                        field.column, field.path, read.entry.uri, field.column,
                    )));
                }
                _ => {}
            }
        }
        let mut df = vec![0u64; scoring.terms.len()];
        for read in &reads {
            for (sum, n) in df.iter_mut().zip(&read.df) {
                *sum += n;
            }
        }
        let idf: Vec<f32> = df.iter().map(|&df| bm25::idf(total.rows, df)).collect();
        let idfs = scoring.atom_idfs(&idf);
        let reads = match atoms {
            1 => reads,
            _ => {
                drop(reads);
                let keep = Keep::Scored {
                    k,
                    avgdl,
                    params,
                    idfs: Arc::from(idfs.as_slice()),
                };
                self.read_field(&field, superfiles, scoring, scope, check, keep)
                    .await?
            }
        };
        let count = match exact_count {
            true => reads.iter().map(|read| read.kept.matched).sum(),
            false => 0,
        };
        let mut hits: Vec<(f32, i128, SuperfileUri, u32)> = Vec::new();
        for read in &reads {
            let kept = &read.kept;
            for (i, &row) in kept.rows.iter().enumerate() {
                let score = match atoms {
                    1 => {
                        let norm = params.dl_norm_k1(kept.lens[i], avgdl);
                        score(&idfs, &[(0, kept.tfs[i])], norm)
                    }
                    _ => kept.scores[i],
                };
                hits.push((score, kept.ids[i], read.entry.uri, row));
            }
        }
        // Ties are ordered by `_id`, as a column's search orders them, and
        // every hit carries its `_id` (hybrid search joins its two lists on
        // it).
        hits.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        hits.truncate(k);
        let hits = hits
            .into_iter()
            .map(|(score, id, superfile, row)| SuperfileHit {
                superfile,
                local_doc_id: row,
                score,
                stable_id: Some(id),
            })
            .collect();
        Ok((hits, count))
    }

    /// Each of `superfiles`' read of `field` for `query`: over the rows the
    /// path index names, the rows whose field has words, each term's
    /// document frequency, and the rows that match, may be hits (within
    /// `scope`, not deleted) and pass `check`, kept as `keep` says.
    async fn read_field(
        &self,
        field: &JsonField,
        superfiles: Vec<Arc<SuperfileEntry>>,
        query: Arc<FieldQuery>,
        scope: Option<&RankScope>,
        check: Option<Arc<RowCheck>>,
        keep: Keep,
    ) -> Result<Vec<FileRead>, QueryError> {
        let manifest = Arc::clone(self.manifest());
        let stored = manifest.stored_schema();
        // A ranked read takes each row's `_id` beside its text: ties order
        // by it, and a superfile keeps only the rows that may place.
        let mut names = vec![field.column.clone()];
        if keep.ranked() {
            names.push(self.options().id_column.clone());
        }
        let names = Arc::new(names);
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let out_schema = hit_output_schema(&stored, &name_refs).map_err(QueryError::DataFusion)?;

        // Where a hit may come from: every superfile, or the scope's
        // superfiles and, where it bounds them, its rows.
        let eligible: Option<Arc<HashMap<SuperfileUri, Option<Admitted>>>> = scope.map(|scope| {
            Arc::new(
                scope
                    .admitted_superfiles()
                    .map(|entry| {
                        let admitted = scope
                            .allow
                            .as_ref()
                            .and_then(|allow| allow.get(&entry.uri).cloned());
                        (entry.uri, admitted)
                    })
                    .collect(),
            )
        });

        let plan = Arc::new(field.candidates(&query.terms));
        let field = Arc::new(field.clone());
        let op_stats = self.op_stats.clone();
        let units: Vec<_> = superfiles.into_iter().map(|entry| (entry, ())).collect();
        dispatch::fanout_with(
            self,
            units,
            true,
            self.open_intent(),
            move |r, entry, tombstones, now, ()| {
                let manifest = Arc::clone(&manifest);
                let field = Arc::clone(&field);
                let query = Arc::clone(&query);
                let plan = Arc::clone(&plan);
                let out_schema = Arc::clone(&out_schema);
                let op_stats = op_stats.clone();
                let eligible = eligible.clone();
                let check = check.clone();
                let keep = keep.clone();
                let names = Arc::clone(&names);
                async move {
                    let pool: &ThreadPool = &manifest.options.reader_pool;
                    let (candidates, _) = plan
                        .evaluate(&r, Some(pool), &TermMemos::new(), &QueryDict::default())
                        .await?;
                    let candidates = match candidates {
                        Some(rows) => rows,
                        None => {
                            let n = u32::try_from(r.n_docs()).map_err(QueryError::internal)?;
                            RoaringBitmap::from_iter(0..n)
                        }
                    };
                    let deleted = match &tombstones {
                        Some(cache) => Some(
                            cache
                                .bitmap_for(entry.superfile_id, now)
                                .map_err(QueryError::tombstone_cache)?,
                        ),
                        None => None,
                    };
                    let hit_rows: Option<Option<RoaringBitmap>> = match &eligible {
                        None => Some(None),
                        Some(eligible) => match eligible.get(&entry.uri) {
                            None => None,
                            Some(None) => Some(None),
                            Some(Some(admitted)) => {
                                Some(Some(admitted_rows(&r, admitted, pool).await?))
                            }
                        },
                    };
                    let budget = Arc::clone(&manifest.options.connection_memory_budget);
                    let mut held = budget.try_reserve(0).map_err(|over| {
                        QueryError::OverBudget(format!(
                            "while keeping a JSON field search's matching rows, {over}"
                        ))
                    })?;
                    let mut cut_at = match keep {
                        Keep::OneAtom { k, .. } | Keep::Scored { k, .. } => {
                            Some(k.saturating_mul(2).max(KEPT_ROWS))
                        }
                        Keep::Rows | Keep::Counts => None,
                    };
                    let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
                    let mut texts = 0u64;
                    let mut df = vec![0u64; query.terms.len()];
                    let mut kept = Kept::default();
                    let mut rows = candidates.iter();
                    loop {
                        let chunk: Vec<u32> = rows.by_ref().take(READ_ROWS).collect();
                        if chunk.is_empty() {
                            break;
                        }
                        let batch = take_file_columns(
                            &manifest,
                            &r,
                            chunk.clone(),
                            &name_refs,
                            &out_schema,
                            &op_stats,
                        )
                        .await
                        .map_err(QueryError::DataFusion)?;
                        let bytes = batch.get_array_memory_size();
                        let _batch_held = budget.try_reserve(bytes).map_err(|over| {
                            QueryError::OverBudget(format!(
                                "while reading a JSON field's text, {over}"
                            ))
                        })?;
                        let column = Arc::clone(batch.column(0));
                        let pooled_field = Arc::clone(&field);
                        let ids = match keep.ranked() {
                            true => Some(
                                batch
                                    .column(1)
                                    .as_any()
                                    .downcast_ref::<Decimal128Array>()
                                    .ok_or_else(|| {
                                        QueryError::Internal("_id column missing".into())
                                    })?
                                    .clone(),
                            ),
                            false => None,
                        };
                        let pooled_query = Arc::clone(&query);
                        let fields = run_on_pool(Some(pool), "JSON field read", move || {
                            read_fields(&column, &pooled_field, &pooled_query)
                        })
                        .await
                        .map_err(QueryError::internal)??;
                        for (at, (&row, field_read)) in chunk.iter().zip(fields).enumerate() {
                            let Some(field_read) = field_read else {
                                continue;
                            };
                            if field_read.words > 0 {
                                texts += 1;
                            }
                            for &(t, _) in &field_read.tfs {
                                df[t] += 1;
                            }
                            let in_scope = match &hit_rows {
                                None => false,
                                Some(None) => true,
                                Some(Some(rows)) => rows.contains(row),
                            };
                            let hit =
                                in_scope && !deleted.as_ref().is_some_and(|d| d.contains(row));
                            if hit && query.matches(&field_read) {
                                let id = ids.as_ref().map(|ids| ids.value(at));
                                kept.push(row, id, &field_read, &query, &keep);
                            }
                        }
                        if let Some(at) = cut_at
                            && kept.len() >= at
                        {
                            kept.check(check.as_deref(), &r).await?;
                            kept.cut(&keep);
                            cut_at = Some(at.max(kept.len().saturating_mul(2)));
                        }
                        hold(&mut held, kept.bytes())?;
                    }
                    kept.check(check.as_deref(), &r).await?;
                    kept.cut(&keep);
                    hold(&mut held, kept.bytes())?;
                    Ok(FileRead {
                        entry,
                        texts,
                        df,
                        kept,
                        _held: held,
                    })
                }
            },
        )
        .await
    }

    /// The live rows `query` matches on `field`, unranked: what
    /// `token_match` returns for a column, or with an exact query what
    /// `exact_match` returns. Hits score `0.0`, and carry their `_id` when
    /// `stamp_stable_ids`.
    pub(crate) async fn field_match_hits(
        &self,
        field: JsonField,
        query: FieldMatch,
        stamp_stable_ids: bool,
    ) -> Result<Vec<SuperfileHit>, QueryError> {
        let Some(query) = query.query()? else {
            return Ok(Vec::new());
        };
        let superfiles = self.field_superfiles(&field).await?;
        let reads = self
            .read_field(&field, superfiles, Arc::new(query), None, None, Keep::Rows)
            .await?;
        let mut hits: Vec<SuperfileHit> = reads
            .iter()
            .flat_map(|read| {
                read.kept.rows.iter().map(|&row| SuperfileHit {
                    superfile: read.entry.uri,
                    local_doc_id: row,
                    score: 0.0,
                    stable_id: None,
                })
            })
            .collect();
        if stamp_stable_ids {
            dispatch::attach_stable_ids_to_hits(self, &mut hits).await?;
        }
        Ok(hits)
    }

    /// How many live rows `query` matches on `field`.
    pub(crate) async fn field_match_count(
        &self,
        field: JsonField,
        query: FieldMatch,
    ) -> Result<u64, QueryError> {
        let hits = self.field_match_hits(field, query, false).await?;
        Ok(hits.len() as u64)
    }

    /// The columns `names` of the live rows `query` matches on `field`, a
    /// batch per superfile sent on `out`; the number of rows sent.
    pub(crate) async fn field_match_columns(
        &self,
        field: JsonField,
        query: FieldMatch,
        names: Vec<String>,
        out: Sender<DfResult<RecordBatch>>,
    ) -> Result<usize, QueryError> {
        let Some(query) = query.query()? else {
            return Ok(0);
        };
        let superfiles = self.field_superfiles(&field).await?;
        let reads = self
            .read_field(&field, superfiles, Arc::new(query), None, None, Keep::Rows)
            .await?;
        let manifest = Arc::clone(self.manifest());
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let out_schema =
            hit_output_schema(&manifest.stored_schema(), &refs).map_err(QueryError::DataFusion)?;
        let names = Arc::new(names);
        let op_stats = self.op_stats.clone();
        let units: Vec<(Arc<SuperfileEntry>, Vec<u32>)> = reads
            .into_iter()
            .filter(|read| read.kept.len() > 0)
            .map(|read| (Arc::clone(&read.entry), read.kept.rows.clone()))
            .collect();
        let sent = dispatch::fanout_with(
            self,
            units,
            false,
            self.open_intent(),
            move |r, _entry, _tombstones, _now, rows: Vec<u32>| {
                let manifest = Arc::clone(&manifest);
                let names = Arc::clone(&names);
                let out_schema = Arc::clone(&out_schema);
                let op_stats = op_stats.clone();
                let out = out.clone();
                async move {
                    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                    let batch =
                        take_file_columns(&manifest, &r, rows, &refs, &out_schema, &op_stats)
                            .await
                            .map_err(QueryError::DataFusion)?;
                    drop(r);
                    let rows = batch.num_rows();
                    out.send(Ok(batch))
                        .await
                        .map_err(|_| QueryError::Internal(MATCH_COLUMNS_CLOSED.to_owned()))?;
                    Ok(rows)
                }
            },
        )
        .await?;
        Ok(sent.into_iter().sum())
    }

    /// `scope` narrowed to the rows `query` matches on `field`, under
    /// `mode`: the rows a search of `field` can return, in rows and free of
    /// deleted rows, as [`Self::match_scope`] narrows it for a column.
    pub(crate) async fn field_match_scope(
        &self,
        field: JsonField,
        query: &str,
        mode: BoolMode,
        scope: &RankScope,
    ) -> Result<CandidateScope, QueryError> {
        let Some(query) = FieldQuery::searched(query, mode)? else {
            return Ok(CandidateScope::empty());
        };
        let superfiles = self.field_superfiles(&field).await?;
        let reads = self
            .read_field(
                &field,
                superfiles,
                Arc::new(query),
                Some(scope),
                None,
                Keep::Rows,
            )
            .await?;
        let mut superfiles = Vec::new();
        let mut allow = HashMap::new();
        for read in reads {
            if read.kept.len() == 0 {
                continue;
            }
            allow.insert(read.entry.uri, Arc::new(read.rows()));
            superfiles.push(read.entry);
        }
        Ok(CandidateScope {
            superfiles,
            allow: Some(allow),
        })
    }
}

/// What an unranked match on a field asks for.
#[derive(Debug, Clone)]
pub(crate) enum FieldMatch {
    /// `token_match`'s query and mode.
    Tokens { query: String, mode: BoolMode },
    /// `exact_match`'s value.
    Exact { value: String },
}

impl FieldMatch {
    fn query(&self) -> Result<Option<FieldQuery>, QueryError> {
        match self {
            Self::Tokens { query, mode } => FieldQuery::searched(query, *mode),
            Self::Exact { value } => Ok(Some(FieldQuery::exact(value))),
        }
    }
}

/// The rows `admitted` names in `r`, blob ids taken to rows through the
/// superfile's map.
async fn admitted_rows(
    r: &Arc<SuperfileReader>,
    admitted: &Admitted,
    pool: &ThreadPool,
) -> Result<RoaringBitmap, QueryError> {
    match admitted {
        Admitted::Rows(rows) => Ok(RoaringBitmap::clone(rows)),
        Admitted::BlobIds(ids) => {
            let r = Arc::clone(r);
            let ids = Arc::clone(ids);
            run_on_pool(Some(pool), "JSON field scope rows", move || {
                let fts = r.fts().ok_or_else(|| {
                    QueryError::Internal("a scoped superfile has no full-text index".to_owned())
                })?;
                let map = fts.doc_map().map_err(QueryError::internal)?;
                Ok(ids
                    .iter()
                    .map(|id| map.row_of(FtsDocId::new(id)).get())
                    .collect())
            })
            .await
            .map_err(QueryError::internal)?
        }
    }
}

/// Each row of `column`'s JSON text read against `query` at `field`;
/// `None` for a row with no text at the field.
fn read_fields(
    column: &ArrayRef,
    field: &JsonField,
    query: &FieldQuery,
) -> Result<Vec<Option<FieldRead>>, QueryError> {
    let keys: Vec<&str> = field.keys.iter().map(String::as_str).collect();
    let read = |json: Option<&str>| {
        json.and_then(|json| field_text(json, &keys))
            .map(|t| query.read(&t))
    };
    Ok(match column.data_type() {
        DataType::Utf8 => column.as_string::<i32>().iter().map(read).collect(),
        DataType::LargeUtf8 => column.as_string::<i64>().iter().map(read).collect(),
        DataType::Utf8View => column.as_string_view().iter().map(read).collect(),
        other => {
            return Err(QueryError::Internal(format!(
                "the JSON column '{}' reads as {other}, not text",
                field.column
            )));
        }
    })
}

/// The words starting with `prefix` of each row's text at `field` in
/// `column`, each once.
fn field_words(
    column: &ArrayRef,
    field: &JsonField,
    prefix: &str,
) -> Result<Vec<String>, QueryError> {
    let keys: Vec<&str> = field.keys.iter().map(String::as_str).collect();
    let mut words: Vec<String> = Vec::new();
    let mut add = |json: Option<&str>| {
        if let Some(text) = json.and_then(|json| field_text(json, &keys)) {
            StandardTokenizer.tokenize_each_inline(&text, |word| {
                if word.starts_with(prefix) {
                    words.push(word.to_owned());
                }
            });
        }
    };
    match column.data_type() {
        DataType::Utf8 => column.as_string::<i32>().iter().for_each(&mut add),
        DataType::LargeUtf8 => column.as_string::<i64>().iter().for_each(&mut add),
        DataType::Utf8View => column.as_string_view().iter().for_each(&mut add),
        other => {
            return Err(QueryError::Internal(format!(
                "the JSON column '{}' reads as {other}, not text",
                field.column
            )));
        }
    }
    Ok(sorted(words))
}
