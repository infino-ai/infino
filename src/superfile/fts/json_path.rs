// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! The `json_path` analyzer: a text column that holds JSON documents,
//! indexed by path.
//!
//! ## What a document is indexed as
//!
//! Two sets of terms, in two namespaces that cannot meet:
//!
//!   - **Bare words**: every token the `standard` analyzer emits for the
//!     document's text, at the positions `standard` gives them. A column-wide
//!     search (`token_match`, `bm25_search`, a phrase) on a `json_path`
//!     column therefore finds the rows a `standard` index on the same text
//!     finds.
//!   - **Path terms**: for every node below the root, the node's path and
//!     what it holds. Each starts with [`SEPARATOR`], a control character no
//!     `standard` token holds, so no bare word is ever a path term.
//!
//! A path term is [`SEPARATOR`], the encoded path, [`SEPARATOR`] again, one
//! kind character and the kind's payload:
//!
//! | kind | payload | emitted for |
//! | --- | --- | --- |
//! | [`KIND_EXISTS`] | none | every node: object, array, string, number, boolean, null |
//! | [`KIND_STRING`] | the string's [head](string_head) | each string |
//! | [`KIND_ESCAPED`] | none | each string whose words its document's bare words may not hold |
//!
//! Only strings have value terms: an equality, a list and a prefix on
//! `json_get_str` look them up. A number, boolean or null is found by its
//! presence term, and the function above the scan reads its value.
//!
//! A word search on a path is not a term of its own: it is the path's
//! presence and the query's bare words. A string's words are among the
//! document's bare words when the text between its quotes is the string
//! itself and the quotes stand apart from it, since a quote then ends a
//! `standard` token. Two strings fail that, and get a [`KIND_ESCAPED`] term
//! instead: one written with an escape (`"a\nb"` splits as `a`, `nb`, the
//! value as `a`, `b`), and one whose first character joins the quote before
//! it into one segment (a combining mark, a joiner, an emoji modifier: word
//! segmentation keeps such a character with the character before it, so
//! the text holds the token `"\u{93f}` where the value alone holds `\u{93f}`).
//! A word search on a path takes every row holding the term as a candidate.
//!
//! ## Paths
//!
//! A path is the keys and array steps from the root, encoded one step at a
//! time, because a JSON key may itself hold a dot (`service.name` is one
//! key) and the JSON functions name keys one by one. A key is `.` followed by
//! the key with `\`, `.`, `[`, `]` and [`SEPARATOR`] escaped by a backslash
//! ([`push_key`]); an array step is `[]`, every element of an array under the
//! same step.
//!
//! A node below an array is also written under its **positioned path**, the
//! same steps with each array step spelled as the element's position (`[0]`),
//! when every element on the way is among the first [`POSITIONED_ELEMENTS`]
//! of its array: its presence term, and its string term if it is a string. A
//! JSON function names a position at every array step, so a call whose
//! positions are all that low is looked up exactly, and a node has at most
//! two paths however its arrays nest: a path spelling some positions and not
//! others is never looked up, and is not written. A later element is found
//! by its `[]` path alone, as is a word search, which reads the escaped mark
//! there. A file analyzed before [`POSITIONS_REVISION`] holds no positioned
//! path.
//!
//! The encoding is injective: an unescaped `.` or `[` always starts a step,
//! and an escape is always two characters. And an encoded path never holds
//! [`SEPARATOR`], so the separator after it ends it: no key or value can
//! forge another path's term, and a value prefix `a` under `.x` (the terms
//! starting `SEP .x SEP s a`) cannot run on into `.x.y`, whose terms hold `.`
//! where that separator stands.
//!
//! ## Bounds, and the documents they leave out
//!
//! A document's first [`MAX_NODES`] nodes are indexed in full. Every node
//! after them keeps its presence term, so its path is still listed and still
//! found by `json_contains`, but not its value terms. A node nested past
//! [`MAX_DEPTH`] keeps its presence and nothing below it is read, and a term
//! longer than [`MAX_TERM_BYTES`] is not written. Each node left without its
//! terms this way, each object that names a key twice (see below), and a
//! document whose object or array stops parsing part way, emits
//! [`UNINDEXED_TERM`] once: its frequency in a document counts these, and its
//! document frequency in a superfile the documents that have any. (A document that is not an object or an array
//! has no path a JSON function can step into, and gets no path term at all.)
//! Every lookup the SQL scan makes on the column is `term OR UNINDEXED_TERM`,
//! so such a document is always a candidate and the function filter above
//! the scan reads it from its text: a slower row, never a missed one.
//!
//! ## Listing the paths
//!
//! Every path a superfile holds has a presence term, and a path's terms sort
//! together (they share `SEP path SEP`, and [`SEPARATOR`] sorts below every
//! character a path continues with), so the paths of a superfile are a walk
//! of its dictionary from [`SEPARATOR`] that reads one term per path and
//! seeks past the rest of the path's terms ([`dictionary_paths`]); a
//! positioned path is passed over, as its `[]` path is listed. The
//! presence term's document frequency is the number of rows holding the
//! path, and the marker's the number of rows the index left partly unread
//! ([`ColumnPaths`]). The table-level term index holds the same terms, with
//! the superfiles and row counts of each.
//!
//! The document is read with `jiter`, the parser the JSON functions read it
//! with, so a string is indexed as exactly the value `json_get_str` returns.
//! Where that function stops at the first of two equal keys, both are
//! indexed, and the object is counted as unindexed: a path below the second
//! key is indexed but not found by the function, so the document must be
//! read for it.

use std::{
    any::Any,
    borrow::Cow,
    collections::HashSet,
    hash::{BuildHasher, BuildHasherDefault, DefaultHasher},
    str::from_utf8,
};

use jiter::{Jiter, JiterError, Peek};
use unicode_segmentation::UnicodeSegmentation;

use super::tokenize::{KEYWORD_TERM_MAX_BYTES, ParsedQuery, StandardTokenizer, Tokenizer};
#[cfg(any(test, feature = "test-helpers"))]
use crate::utils::terms::{TermBlocks, make_key};

/// Name of the `json_path` tokenizer.
pub const JSON_PATH_TOKENIZER: &str = "json_path";

/// Opens every path term and ends its path. A control character: no
/// `standard` token holds one, so no bare word is ever a path term, and a key
/// holding it is escaped.
pub(crate) const SEPARATOR: char = '\u{1f}';

/// Marks a document some of whose nodes are not indexed (see the module
/// docs). Starts with two separators: every path term has an encoded path,
/// which starts with `.` or `[`, after its first.
pub(crate) const UNINDEXED_TERM: &str = "\u{1f}\u{1f}unindexed";

/// The node exists.
pub(crate) const KIND_EXISTS: char = 'e';
/// A string, as its [head](string_head).
pub(crate) const KIND_STRING: char = 's';
/// A string whose words its document's bare words may not hold: written
/// with a `\` escape, or starting with a character that joins the quote
/// before it (see the module docs).
pub(crate) const KIND_ESCAPED: char = 'x';

/// The longest string, in bytes, indexed whole. A longer string is indexed
/// by its first bytes up to this many, cut at a character boundary: what an
/// equality on a long literal and a long prefix look up (see
/// [`string_head`]).
pub(crate) const STRING_HEAD_BYTES: usize = 256;

/// Most nodes of one document indexed: every key's value and every array
/// element counts, so the path terms of a document are bounded however its
/// nodes nest.
pub(crate) const MAX_NODES: usize = 10_000;

/// Deepest nesting indexed: the root's children are at depth 1.
pub(crate) const MAX_DEPTH: usize = 64;

/// Longest path term, the longest term any column takes.
pub(crate) const MAX_TERM_BYTES: usize = KEYWORD_TERM_MAX_BYTES;

/// Elements at the start of each array whose nodes are also written under
/// their positioned paths (see the module docs). Each writes its subtree's
/// presence and string terms a second time, so the bound keeps the added
/// terms to those of each array's first element, the one a reader of an
/// array most often names.
pub(crate) const POSITIONED_ELEMENTS: usize = 1;

/// The first revision of the `json_path` analysis that writes positioned
/// paths. A file analyzed at an older one holds none, so a lookup there
/// reads the `[]` path instead and checks its rows against their text.
pub(crate) const POSITIONS_REVISION: u32 = 2;

/// Bytes of a quote and one character after it, the most UTF-8 takes.
const QUOTED_CHAR_BYTES: usize = 1 + 4;

/// [`SEPARATOR`] as the one byte it encodes to.
const SEPARATOR_BYTE: u8 = 0x1F;

/// A byte no UTF-8 text holds: a key ending in it sorts after every term
/// that shares the rest of it, so a dictionary walk resumed from it skips
/// them all.
#[cfg(any(test, feature = "test-helpers"))]
const PAST_EVERY_TERM: u8 = 0xFF;

/// Indexes a text column of JSON documents by path; see the module docs.
#[derive(Debug, Clone, Copy)]
pub struct JsonPathTokenizer {
    /// Whether nodes below an array are also written under their positioned
    /// paths: from [`POSITIONS_REVISION`] on.
    positions: bool,
}

impl Default for JsonPathTokenizer {
    /// The analysis this engine writes.
    fn default() -> Self {
        Self { positions: true }
    }
}

impl JsonPathTokenizer {
    /// The analysis as revision `revision` of it wrote a document: with
    /// positioned paths from [`POSITIONS_REVISION`] on.
    pub(crate) fn at_revision(revision: u32) -> Self {
        Self {
            positions: revision >= POSITIONS_REVISION,
        }
    }

    /// Every term of `text` with its position: the bare words first, at
    /// their `standard` positions, then the path terms numbered from 0 on
    /// their own. A path term's positions are never read: a query is
    /// analyzed into bare words only, so no phrase holds a path term, and
    /// small numbers keep the positions of a positional column short.
    pub fn tokenize_each_inline_positioned<F: FnMut(&str, u64)>(&self, text: &str, mut f: F) {
        let mut position = 0u64;
        StandardTokenizer.tokenize_each_inline(text, |token| {
            f(token, position);
            position += 1;
        });
        position = 0;
        path_terms(text, self.positions, |term| {
            f(term, position);
            position += 1;
        });
    }
}

impl Tokenizer for JsonPathTokenizer {
    fn name(&self) -> &'static str {
        JSON_PATH_TOKENIZER
    }

    /// The query side: the bare words of `text`, as `standard` gives them.
    /// Every caller of this method analyzes a query or a literal to look
    /// up, never a document to index, and a query is looked up among the
    /// bare words (see [`Self::tokenize_each_query`]). A document is indexed
    /// through [`Self::tokenize_each`] and its positioned sibling.
    fn tokenize<'a>(&'a self, text: &'a str) -> Box<dyn Iterator<Item = String> + 'a> {
        StandardTokenizer.tokenize(text)
    }

    fn tokenize_each(&self, text: &str, f: &mut dyn FnMut(&str)) {
        self.tokenize_each_inline_positioned(text, |t, _| f(t));
    }

    fn tokenize_each_positioned(&self, text: &str, f: &mut dyn FnMut(&str, u64)) {
        self.tokenize_each_inline_positioned(text, f);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    /// A search on the column is a search of its bare words, split as
    /// `standard` splits them. Path terms are looked up by the SQL scan's
    /// JSON predicates, never by a search's query text.
    fn tokenize_each_query<'q>(&self, text: &'q str, f: &mut dyn FnMut(Cow<'q, str>)) {
        StandardTokenizer.tokenize_each_query(text, f);
    }

    fn tokenize_each_query_positioned<'q>(
        &self,
        text: &'q str,
        f: &mut dyn FnMut(Cow<'q, str>, u64),
    ) {
        StandardTokenizer.tokenize_each_query_positioned(text, f);
    }

    fn parse<'q>(&self, query: &'q str) -> ParsedQuery<'q> {
        StandardTokenizer.parse(query)
    }

    fn parse_unquoted_segment<'q>(&self, segment: &'q str, parsed: &mut ParsedQuery<'q>) {
        StandardTokenizer.parse_unquoted_segment(segment, parsed);
    }
}

/// Whether `term` is a path term rather than a bare word. A document's
/// length, which BM25 normalizes by, counts only its bare words, so a column
/// indexed by `json_path` ranks a column-wide search exactly as `standard`.
#[inline]
pub(crate) fn is_path_term(term: &str) -> bool {
    term.starts_with(SEPARATOR)
}

/// Whether the table-level term index lists `term`, of a `json_path`
/// column: every bare word, and of the path terms the presence and escaped
/// terms (at most one each per path, a positioned path's included) and the
/// unindexed marker. A string's value term stays in the superfile's own
/// dictionary: they are many, nearly every one in one document, and the SQL
/// scan finds them there.
///
/// Written for a `json_path` column only, and read for every column: a
/// reader that finds a term it says is not listed asks the superfile, as it
/// does for a superfile the index does not cover, which is never wrong.
pub(crate) fn listed_in_term_index(term: &[u8]) -> bool {
    match path_term_kind(term) {
        None | Some(Some(KIND_EXISTS | KIND_ESCAPED)) => true,
        Some(_) => term == UNINDEXED_TERM.as_bytes(),
    }
}

/// Whether the table-level term index keeps a head of best documents for
/// `term`, of a `json_path` column: a bare word's, which BM25 scores. A path
/// term (presence, the unindexed marker) is looked up for the rows that
/// hold it and never scored, so the index keeps where it is and how many
/// rows hold it, but no head: its tail is then its bound, every document
/// left out.
pub(crate) fn headed_in_term_index(term: &[u8]) -> bool {
    term.first() != Some(&SEPARATOR_BYTE)
}

/// The kind of a dictionary term: `None` for a bare word, `Some(None)` for
/// the unindexed marker (or bytes no path term has), and `Some(Some(kind))`
/// for a path term of that kind.
pub(crate) fn path_term_kind(term: &[u8]) -> Option<Option<char>> {
    let rest = term.strip_prefix(&[SEPARATOR as u8])?;
    let end = rest.iter().position(|&b| b == SEPARATOR as u8);
    Some(match end {
        Some(end) if end > 0 => rest.get(end + 1).map(|&b| char::from(b)),
        _ => None,
    })
}

/// One step of a path, as the JSON functions take it: an object key or an
/// array position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PathStep<'a> {
    Key(&'a str),
    /// The element at this position of an array, counted from 0.
    At(u64),
}

/// Append `key` to `path` as one object step.
fn push_key(path: &mut String, key: &str) {
    path.push('.');
    for c in key.chars() {
        match c {
            '\\' | '.' | '[' | ']' => {
                path.push('\\');
                path.push(c);
            }
            SEPARATOR => path.push_str("\\u"),
            c => path.push(c),
        }
    }
}

/// Append one array step to `path`.
fn push_element(path: &mut String) {
    path.push_str("[]");
}

/// Append the array step to the element at `position` to `path`, as a
/// positioned path spells it.
fn push_position(path: &mut String, position: u64) {
    path.push('[');
    path.push_str(&position.to_string());
    path.push(']');
}

/// The encoded path of `steps`, as the index spells it, every array step
/// any element: a position reads as any element.
pub(crate) fn encode_path(steps: &[PathStep<'_>]) -> String {
    let mut path = String::new();
    for step in steps {
        match step {
            PathStep::Key(key) => push_key(&mut path, key),
            PathStep::At(_) => push_element(&mut path),
        }
    }
    path
}

/// The positioned path of `steps` (see the module docs): a path of keys is
/// its own. `None` when a position is past the first
/// [`POSITIONED_ELEMENTS`], which no positioned path spells.
pub(crate) fn encode_positioned_path(steps: &[PathStep<'_>]) -> Option<String> {
    let mut path = String::new();
    for step in steps {
        match *step {
            PathStep::Key(key) => push_key(&mut path, key),
            PathStep::At(position) if position < POSITIONED_ELEMENTS as u64 => {
                push_position(&mut path, position);
            }
            PathStep::At(_) => return None,
        }
    }
    Some(path)
}

/// `path` with each position read as any element; `None` when it names no
/// position. A `[` not escaped always opens an array step, and the step
/// runs to the next `]`.
fn any_element_path(path: &str) -> Option<String> {
    let mut out = String::with_capacity(path.len());
    let mut positioned = false;
    let mut chars = path.chars();
    while let Some(c) = chars.next() {
        out.push(c);
        match c {
            '\\' => out.extend(chars.next()),
            '[' => {
                for c in chars.by_ref() {
                    if c == ']' {
                        break;
                    }
                    positioned = true;
                }
                out.push(']');
            }
            _ => {}
        }
    }
    positioned.then_some(out)
}

/// `term` with the positions of its path read as any element: the term a
/// file analyzed before [`POSITIONS_REVISION`] holds in its place, holding
/// every row `term` holds there. `None` when `term` is no path term or its
/// path names no position.
pub(crate) fn any_element_term(term: &str) -> Option<String> {
    let rest = term.strip_prefix(SEPARATOR)?;
    let (path, payload) = rest.split_at(rest.find(SEPARATOR)?);
    let mut out = String::with_capacity(term.len());
    out.push(SEPARATOR);
    out.push_str(&any_element_path(path)?);
    out.push_str(payload);
    Some(out)
}

/// The steps of an encoded path, a key as `Some` and an array step as
/// `None`; `None` for text [`encode_path`] does not write.
pub fn decode_path(path: &str) -> Option<Vec<Option<String>>> {
    let mut steps = Vec::new();
    let mut chars = path.chars();
    let mut next = chars.next();
    while let Some(c) = next {
        match c {
            '[' => {
                (chars.next()? == ']').then_some(())?;
                steps.push(None);
                next = chars.next();
            }
            '.' => {
                let mut key = String::new();
                next = loop {
                    match chars.next() {
                        Some('\\') => match chars.next()? {
                            'u' => key.push(SEPARATOR),
                            c @ ('\\' | '.' | '[' | ']') => key.push(c),
                            _ => return None,
                        },
                        Some(SEPARATOR | ']') => return None,
                        Some(c @ ('.' | '[')) => break Some(c),
                        Some(c) => key.push(c),
                        None => break None,
                    }
                };
                steps.push(Some(key));
            }
            _ => return None,
        }
    }
    Some(steps)
}

/// The paths of one `json_path` column in one superfile.
#[cfg(any(test, feature = "test-helpers"))]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ColumnPaths {
    /// Each distinct path (as [`encode_path`] spells it, [`decode_path`]
    /// reads it back) with the number of rows holding it, in lex order of
    /// the encoding.
    pub paths: Vec<(String, u64)>,
    /// Rows the index left partly unread (see [`UNINDEXED_TERM`]): a path
    /// of theirs too long to index is missing from `paths`.
    pub unindexed_rows: u64,
}

/// A string one `json_path` column holds at one path in one superfile, as
/// its string term holds it ([`string_head`]), with the rows holding it.
#[cfg(any(test, feature = "test-helpers"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathString {
    /// The string, or its head when [`Self::whole`] is false.
    pub head: String,
    /// Rows holding, at the path, a string with this head.
    pub rows: u64,
    /// Whether no longer string has this head ([`string_is_its_head`]), so
    /// `rows` counts the rows holding exactly this string.
    pub whole: bool,
}

/// The strings one `json_path` column holds at some of its paths in one
/// superfile ([`FtsReader::json_path_strings`]).
///
/// [`FtsReader::json_path_strings`]: crate::superfile::fts::reader::FtsReader::json_path_strings
#[cfg(any(test, feature = "test-helpers"))]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PathStrings {
    /// Each path's strings, in the order the paths were asked for, each
    /// list in lex order of the heads.
    pub paths: Vec<Vec<PathString>>,
    /// Rows the index left partly unread (see [`UNINDEXED_TERM`]): a string
    /// of theirs may be missing from `paths`, so the lists count every
    /// string only when this is 0.
    pub unindexed_rows: u64,
}

/// The start of every string term at `path`, which the strings' heads
/// follow.
#[cfg(any(test, feature = "test-helpers"))]
pub(crate) fn string_terms_start(path: &str) -> String {
    term_head(path, KIND_STRING)
}

/// Every distinct path `column` holds in the term dictionary `dict`, in lex
/// order: one dictionary step per path, then a seek past its other terms.
#[cfg(any(test, feature = "test-helpers"))]
pub(crate) fn dictionary_paths(dict: &TermBlocks<'_>, column: &str) -> Vec<String> {
    let mut prefix = make_key(column, "");
    prefix.push(SEPARATOR_BYTE);
    let mut from = prefix.clone();
    let mut paths = Vec::new();
    loop {
        let mut key = None;
        dict.for_each_from(&prefix, &from, |k, _| {
            key = Some(k.to_vec());
            false
        });
        let Some(key) = key else {
            return paths;
        };
        let term = &key[prefix.len()..];
        let Some(end) = term.iter().position(|&b| b == SEPARATOR_BYTE) else {
            return paths;
        };
        let path = &term[..end];
        // The empty path is the marker's: the root is not a path.
        if let Ok(path) = from_utf8(path)
            && !path.is_empty()
            && any_element_path(path).is_none()
        {
            paths.push(path.to_owned());
        }
        from.truncate(prefix.len());
        from.extend_from_slice(path);
        from.extend_from_slice(&[SEPARATOR_BYTE, PAST_EVERY_TERM]);
    }
}

/// The start of every term of kind `kind` under `path`: the term with an
/// empty payload.
fn term_head(path: &str, kind: char) -> String {
    let mut term = String::with_capacity(path.len() + 3);
    term.push(SEPARATOR);
    term.push_str(path);
    term.push(SEPARATOR);
    term.push(kind);
    term
}

/// The term that says a node exists at `path`.
pub(crate) fn exists_term(path: &str) -> String {
    term_head(path, KIND_EXISTS)
}

/// `value` as a string term holds it: whole up to [`STRING_HEAD_BYTES`],
/// otherwise its longest prefix of at most that many bytes that ends on a
/// character boundary.
///
/// Two strings with the same head share a term, so a term reads as "a
/// string with this head", which the function filter above the scan narrows
/// to the value. A string starts with a prefix `p` exactly when its head
/// starts with `p`, for `p` up to [`STRING_HEAD_BYTES`]; a longer `p` it
/// starts with has the same head as the string.
pub(crate) fn string_head(value: &str) -> &str {
    if value.len() <= STRING_HEAD_BYTES {
        return value;
    }
    let mut end = STRING_HEAD_BYTES;
    while !value.is_char_boundary(end) {
        end -= 1;
    }
    &value[..end]
}

/// Whether `value` is the head of no longer string, so a string term with
/// its head holds exactly the strings equal to it. A longer string's head
/// ends on the last character boundary at or before [`STRING_HEAD_BYTES`],
/// at most three bytes short of it.
pub(crate) fn string_is_its_head(value: &str) -> bool {
    value.len() + QUOTED_CHAR_BYTES - 1 <= STRING_HEAD_BYTES
}

/// The term of the string `value` at `path`.
pub(crate) fn string_term(path: &str, value: &str) -> String {
    let mut term = term_head(path, KIND_STRING);
    term.push_str(string_head(value));
    term
}

/// How the strings at a path that start with a prefix are found in the
/// dictionary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PrefixLookup {
    /// Every term that starts with this.
    Prefix(String),
    /// This one term: the prefix is longer than a head, so every string
    /// starting with it has the prefix's own head.
    Exact(String),
}

/// The lookup for strings at `path` that start with `prefix`.
pub(crate) fn string_prefix(path: &str, prefix: &str) -> PrefixLookup {
    if prefix.len() <= STRING_HEAD_BYTES {
        let mut head = term_head(path, KIND_STRING);
        head.push_str(prefix);
        PrefixLookup::Prefix(head)
    } else {
        PrefixLookup::Exact(string_term(path, prefix))
    }
}

/// The term of a string at `path` whose words the bare words may not hold.
pub(crate) fn escaped_term(path: &str) -> String {
    term_head(path, KIND_ESCAPED)
}

/// Whether `value`'s first character joins the quote written before it
/// into one word segment, so the text's tokens differ from the value's own
/// (see the module docs). Only a non-ASCII character can: every ASCII one
/// starts a segment of its own after a quote.
fn joins_opening_quote(value: &str) -> bool {
    let Some(first) = value.chars().next().filter(|c| !c.is_ascii()) else {
        return false;
    };
    let mut quoted = [0u8; QUOTED_CHAR_BYTES];
    quoted[0] = b'"';
    let len = 1 + first.encode_utf8(&mut quoted[1..]).len();
    from_utf8(&quoted[..len]).is_ok_and(|text| text.split_word_bounds().nth(1).is_none())
}

/// One node of a document, as [`flatten`] reads it: what it holds, typed
/// as JSON types it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum JsonNode<'a> {
    /// An object; its members follow as nodes of their own.
    Object,
    /// An array; its elements follow as nodes of their own.
    Array,
    /// A string, unescaped, and whether the text wrote it with an escape.
    String {
        value: &'a str,
        escaped: bool,
    },
    /// A number, as written.
    Number(&'a [u8]),
    Bool(bool),
    Null,
}

/// What [`flatten`] reports, node by node.
///
/// The walk is the one pass every per-path structure is built from: the
/// path terms here, and anything later that keeps values per path.
pub(crate) trait FlattenVisitor {
    /// The `ordinal`-th node of the document (counted from 1, in document
    /// order), at the encoded `path`.
    fn node(&mut self, path: &str, node: JsonNode<'_>, ordinal: usize);

    /// Whether the walk also reports nodes at their positioned paths, to
    /// [`Self::positioned`].
    fn positions(&self) -> bool {
        false
    }

    /// The node [`Self::node`] was just given, at its positioned `path`
    /// (see the module docs): reported for a node below an array whose every
    /// element on the way is among the first [`POSITIONED_ELEMENTS`], when
    /// [`Self::positions`] asks for it.
    fn positioned(&mut self, _path: &str, _node: JsonNode<'_>, _ordinal: usize) {}

    /// The array [`Self::node`] was given at `path` ends, after its
    /// elements: `written` is the array as the text writes it.
    fn array_end(&mut self, _path: &str, _written: &[u8]) {}

    /// The walk read the whole root without a break; `alone` says whether
    /// only whitespace follows it, as a well-formed document has.
    fn root_end(&mut self, _alone: bool) {}

    /// A node at `path` nested past [`MAX_DEPTH`]: the walk does not enter
    /// it, so neither it nor anything below it is reported as a node.
    fn too_deep(&mut self, path: &str);

    /// The text stops parsing part way through an object or array: the
    /// nodes before the break were reported, and none after it.
    fn broken(&mut self);

    /// An object at `path` names a key twice. The JSON functions read the
    /// first and never step into the second, which was reported all the
    /// same: its nodes' paths hold rows no function call finds.
    fn repeated_key(&mut self, path: &str);
}

/// Walk every node below the root of `text`, in document order, reporting
/// each to `visitor` with its path. A root that is not an object or an
/// array, or not JSON at all, holds no path the JSON functions can step
/// into, and reports nothing.
pub(crate) fn flatten<V: FlattenVisitor>(text: &str, visitor: &mut V) {
    let mut jiter = Jiter::new(text.as_bytes());
    let Ok(root) = jiter.peek() else {
        return;
    };
    if root != Peek::Object && root != Peek::Array {
        return;
    }
    let mut walk = Walk {
        path: String::new(),
        positions: visitor.positions(),
        positioned: String::new(),
        elements: 0,
        past: 0,
        nodes: 0,
        visitor,
    };
    if walk.children(&mut jiter, root, 0).is_err() {
        walk.visitor.broken();
    } else {
        walk.visitor.root_end(jiter.finish().is_ok());
    }
}

/// The text stopped parsing.
#[derive(Debug)]
struct Broken;

impl From<JiterError> for Broken {
    fn from(_: JiterError) -> Self {
        Broken
    }
}

/// Keys an object's walk keeps in a list before it moves them to a set: a
/// short list is searched faster than a set is hashed into, and a set keeps
/// a wide object's walk linear in its keys.
const LISTED_KEYS: usize = 16;

/// The keys of one object read so far, by hash: two equal keys hash alike,
/// and two different keys that collide only cost a repeat reported where
/// there is none, which makes the document's rows checked, never missed.
#[derive(Default)]
struct SeenKeys {
    listed: Vec<u64>,
    hashed: Option<HashSet<u64>>,
}

impl SeenKeys {
    /// Add `key`: `false` when the object already named it.
    fn insert(&mut self, key: &str) -> bool {
        let hash = BuildHasherDefault::<DefaultHasher>::default().hash_one(key);
        if let Some(hashed) = &mut self.hashed {
            return hashed.insert(hash);
        }
        if self.listed.contains(&hash) {
            return false;
        }
        self.listed.push(hash);
        if self.listed.len() > LISTED_KEYS {
            self.hashed = Some(self.listed.drain(..).collect());
        }
        true
    }
}

/// The state of one document's walk: the path of the node being read and
/// the nodes read so far.
struct Walk<'v, V> {
    path: String,
    /// Whether positioned paths are reported.
    positions: bool,
    /// The node's positioned path, while no element on the way is past the
    /// first [`POSITIONED_ELEMENTS`].
    positioned: String,
    /// Array steps on the node's path.
    elements: usize,
    /// Array steps on the node's path to an element past the first
    /// [`POSITIONED_ELEMENTS`]: a node with any has no positioned path.
    past: usize,
    nodes: usize,
    visitor: &'v mut V,
}

impl<V: FlattenVisitor> Walk<'_, V> {
    /// Read the children of the object or array `peek` starts, at `depth`.
    fn children(&mut self, jiter: &mut Jiter<'_>, peek: Peek, depth: usize) -> Result<(), Broken> {
        let base = self.path.len();
        let positioned_base = self.positioned.len();
        if peek == Peek::Object {
            // One repeat is reported per object; past it the keys are not
            // tracked.
            let mut seen = SeenKeys::default();
            let mut repeated = false;
            let mut key = jiter.known_object()?;
            while let Some(k) = key {
                if !repeated && !seen.insert(k) {
                    self.visitor.repeated_key(&self.path);
                    repeated = true;
                }
                push_key(&mut self.path, k);
                if self.positions && self.past == 0 {
                    self.positioned.push_str(&self.path[base..]);
                }
                let child = jiter.peek()?;
                self.node(jiter, child, depth + 1)?;
                self.path.truncate(base);
                self.positioned.truncate(positioned_base);
                key = jiter.next_key()?;
            }
        } else {
            let mut item = jiter.known_array()?;
            let mut position = 0u64;
            while let Some(child) = item {
                push_element(&mut self.path);
                let past = position >= POSITIONED_ELEMENTS as u64;
                if self.positions {
                    self.elements += 1;
                    if past {
                        self.past += 1;
                    } else if self.past == 0 {
                        push_position(&mut self.positioned, position);
                    }
                }
                self.node(jiter, child, depth + 1)?;
                self.path.truncate(base);
                if self.positions {
                    self.elements -= 1;
                    self.past -= usize::from(past);
                    self.positioned.truncate(positioned_base);
                }
                position += 1;
                item = jiter.array_step()?;
            }
        }
        Ok(())
    }

    /// Report the node `node` at the current path, and at its positioned
    /// path when it has one that differs.
    fn report(&mut self, node: JsonNode<'_>, ordinal: usize) {
        self.visitor.node(&self.path, node, ordinal);
        if self.positions && self.elements > 0 && self.past == 0 {
            self.visitor.positioned(&self.positioned, node, ordinal);
        }
    }

    /// Read the node `peek` starts, at `self.path` and `depth`, and all
    /// below it.
    fn node(&mut self, jiter: &mut Jiter<'_>, peek: Peek, depth: usize) -> Result<(), Broken> {
        if depth > MAX_DEPTH {
            self.visitor.too_deep(&self.path);
            jiter.known_skip(peek)?;
            return Ok(());
        }
        self.nodes += 1;
        let ordinal = self.nodes;
        match peek {
            Peek::Object => {
                self.report(JsonNode::Object, ordinal);
                self.children(jiter, peek, depth)
            }
            Peek::Array => {
                let start = jiter.current_index();
                self.report(JsonNode::Array, ordinal);
                self.children(jiter, peek, depth)?;
                self.visitor
                    .array_end(&self.path, jiter.slice_to_current(start));
                Ok(())
            }
            Peek::String => {
                let start = jiter.current_index();
                jiter.known_skip(peek)?;
                // The string as written, quotes and all. Only an escape
                // writes a backslash inside a string: without one the value
                // is the text between the quotes, and with one it is read
                // again, decoded.
                let raw = jiter.slice_to_current(start);
                if raw.contains(&b'\\') {
                    let mut decoder = Jiter::new(raw);
                    let value = decoder.next_str()?;
                    let node = JsonNode::String {
                        value,
                        escaped: true,
                    };
                    self.report(node, ordinal);
                } else {
                    let body = raw
                        .strip_prefix(b"\"")
                        .and_then(|rest| rest.strip_suffix(b"\""))
                        .ok_or(Broken)?;
                    let value = from_utf8(body).map_err(|_| Broken)?;
                    let node = JsonNode::String {
                        value,
                        escaped: false,
                    };
                    self.report(node, ordinal);
                }
                Ok(())
            }
            Peek::True | Peek::False => {
                let value = jiter.known_bool(peek)?;
                self.report(JsonNode::Bool(value), ordinal);
                Ok(())
            }
            Peek::Null => {
                jiter.known_null()?;
                self.report(JsonNode::Null, ordinal);
                Ok(())
            }
            _ if peek.is_num() => {
                let raw = jiter.known_number_bytes(peek)?;
                self.report(JsonNode::Number(raw), ordinal);
                Ok(())
            }
            _ => Err(Broken),
        }
    }
}

/// Call `f` with every path term of `text` (see the module docs), those of
/// the positioned paths too when `positions`.
pub(crate) fn path_terms<F: FnMut(&str)>(text: &str, positions: bool, f: F) {
    let mut emitter = TermEmitter {
        term: String::new(),
        emit: f,
        positions,
        node_unindexed: false,
    };
    flatten(text, &mut emitter);
}

/// Turns the walk's nodes into path terms, built in one reused buffer.
struct TermEmitter<F> {
    term: String,
    emit: F,
    /// Whether nodes are written under their positioned paths too.
    positions: bool,
    /// Whether the node last reported was counted as unindexed, so its
    /// positioned path does not count it again.
    node_unindexed: bool,
}

impl<F: FnMut(&str)> TermEmitter<F> {
    /// Emit the term of kind `kind` and `payload` at `path`. A term longer
    /// than any term may be is not emitted; `false` then.
    fn term(&mut self, path: &str, kind: char, payload: &str) -> bool {
        self.term.clear();
        self.term.push(SEPARATOR);
        self.term.push_str(path);
        self.term.push(SEPARATOR);
        self.term.push(kind);
        self.term.push_str(payload);
        if self.term.len() > MAX_TERM_BYTES {
            return false;
        }
        (self.emit)(&self.term);
        true
    }

    /// Count one node whose value is not indexed.
    fn unindexed(&mut self) {
        (self.emit)(UNINDEXED_TERM);
    }

    /// Emit the value terms of `node` at `path`; `false` when one of them is
    /// too long to emit.
    fn value(&mut self, path: &str, node: JsonNode<'_>) -> bool {
        match node {
            JsonNode::String { value, escaped } => {
                let head = self.term(path, KIND_STRING, string_head(value));
                let apart = !escaped && !joins_opening_quote(value);
                let words = apart || self.term(path, KIND_ESCAPED, "");
                head && words
            }
            JsonNode::Object
            | JsonNode::Array
            | JsonNode::Number(_)
            | JsonNode::Bool(_)
            | JsonNode::Null => true,
        }
    }
}

impl<F: FnMut(&str)> FlattenVisitor for TermEmitter<F> {
    fn node(&mut self, path: &str, node: JsonNode<'_>, ordinal: usize) {
        let exists = self.term(path, KIND_EXISTS, "");
        // Past the node bound a node keeps its presence, so its path stays
        // listed and looked up, and is counted as unindexed for its value.
        let valued = ordinal <= MAX_NODES && self.value(path, node);
        self.node_unindexed = !exists || !valued;
        if self.node_unindexed {
            self.unindexed();
        }
    }

    fn positions(&self) -> bool {
        self.positions
    }

    /// The node's presence, and its string's head: what a positioned lookup
    /// reads. A word search reads the `[]` path, so the escaped mark is not
    /// written again.
    fn positioned(&mut self, path: &str, node: JsonNode<'_>, ordinal: usize) {
        let exists = self.term(path, KIND_EXISTS, "");
        let valued = match node {
            JsonNode::String { value, .. } if ordinal <= MAX_NODES => {
                self.term(path, KIND_STRING, string_head(value))
            }
            _ => true,
        };
        if (!exists || !valued) && !self.node_unindexed {
            self.unindexed();
        }
    }

    fn too_deep(&mut self, path: &str) {
        self.term(path, KIND_EXISTS, "");
        self.unindexed();
    }

    fn broken(&mut self) {
        self.unindexed();
    }

    fn repeated_key(&mut self, _path: &str) {
        self.unindexed();
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use super::*;
    use crate::utils::terms::{TermDictBuilder, value::DictEntry};

    /// Separator as a one-character string, for building expected terms.
    const SEP: &str = "\u{1f}";

    /// Nodes of a flat object holding one more than [`MAX_NODES`] keys.
    const OVER_CAP_KEYS: usize = MAX_NODES + 1;

    /// The path terms of `doc`, in emission order.
    fn paths(doc: &str) -> Vec<String> {
        let mut out = Vec::new();
        path_terms(doc, true, |t| out.push(t.to_owned()));
        out
    }

    /// The path terms of `doc`, as a set.
    fn path_set(doc: &str) -> BTreeSet<String> {
        paths(doc).into_iter().collect()
    }

    /// A term spelled out: separator, path, separator, kind, payload.
    fn term(path: &str, kind: char, payload: &str) -> String {
        format!("{SEP}{path}{SEP}{kind}{payload}")
    }

    /// Every term `doc` is indexed under, with positions.
    fn all_terms(doc: &str) -> Vec<(String, u64)> {
        let mut out = Vec::new();
        JsonPathTokenizer::default()
            .tokenize_each_positioned(doc, &mut |t, p| out.push((t.to_owned(), p)));
        out
    }

    #[test]
    fn a_document_is_indexed_by_path_and_string_value() {
        let got = path_set(
            r#"{"account":{"tier":"Gold plus","seats":12,"ratio":0.5,"trial":false,"note":null},"tags":["a","b"]}"#,
        );
        let want: BTreeSet<String> = [
            term(".account", KIND_EXISTS, ""),
            term(".account.tier", KIND_EXISTS, ""),
            term(".account.tier", KIND_STRING, "Gold plus"),
            term(".account.seats", KIND_EXISTS, ""),
            term(".account.ratio", KIND_EXISTS, ""),
            term(".account.trial", KIND_EXISTS, ""),
            term(".account.note", KIND_EXISTS, ""),
            term(".tags", KIND_EXISTS, ""),
            term(".tags[]", KIND_EXISTS, ""),
            term(".tags[]", KIND_STRING, "a"),
            term(".tags[]", KIND_STRING, "b"),
            // The first element again, under its position.
            term(".tags[0]", KIND_EXISTS, ""),
            term(".tags[0]", KIND_STRING, "a"),
        ]
        .into_iter()
        .collect();
        assert_eq!(got, want);
    }

    /// A node below arrays is written under its positioned path while every
    /// element on the way is among the first [`POSITIONED_ELEMENTS`], and
    /// under no path that spells some positions and not others.
    #[test]
    fn the_first_elements_are_also_indexed_by_position() {
        assert_eq!(POSITIONED_ELEMENTS, 1, "the expectations below spell it");
        let doc = r#"{"m":[[{"k":"a"},"b"],["c",{"k":"d"}]],"e":[],"s":["a\nb"]}"#;
        let got: BTreeSet<String> = path_set(doc)
            .into_iter()
            .filter(|t| t.contains('[') && !t.contains("[]"))
            .collect();
        let want: BTreeSet<String> = [
            term(".m[0]", KIND_EXISTS, ""),
            term(".m[0][0]", KIND_EXISTS, ""),
            term(".m[0][0].k", KIND_EXISTS, ""),
            term(".m[0][0].k", KIND_STRING, "a"),
            // A string written with an escape: its value, and no mark.
            term(".s[0]", KIND_EXISTS, ""),
            term(".s[0]", KIND_STRING, "a\nb"),
        ]
        .into_iter()
        .collect();
        assert_eq!(got, want);
        // Every node keeps its `[]` path, the second elements included.
        let all = path_set(doc);
        for any in [".m[][]", ".m[][].k"] {
            assert!(all.contains(&exists_term(any)), "{any}");
        }
        assert!(all.contains(&string_term(".m[][].k", "d")));
        assert!(all.contains(&escaped_term(".s[]")));
        assert!(!all.contains(&escaped_term(".s[0]")));
        // A root array's elements are positioned from the root.
        assert!(path_set(r#"[{"a":1},2]"#).contains(&exists_term("[0].a")));
        assert!(!path_set(r#"[{"a":1},2]"#).contains(&exists_term("[1]")));
        // An analysis before positioned paths writes none of these.
        let mut older = BTreeSet::new();
        JsonPathTokenizer::at_revision(POSITIONS_REVISION - 1).tokenize_each(doc, &mut |t| {
            older.insert(t.to_owned());
        });
        let mut current = BTreeSet::new();
        JsonPathTokenizer::default().tokenize_each(doc, &mut |t| {
            current.insert(t.to_owned());
        });
        let added: BTreeSet<String> = current.difference(&older).cloned().collect();
        assert_eq!(added, want);
    }

    /// A positioned path's lookups find their `[]` terms on a file that
    /// has none of its own, and every other term is left alone.
    #[test]
    fn a_positioned_term_reads_as_any_element() {
        let steps = [
            PathStep::Key("items"),
            PathStep::At(0),
            PathStep::Key("a[0]"),
            PathStep::At(0),
        ];
        let positioned = encode_positioned_path(&steps).expect("positions within the first");
        assert_eq!(positioned, r".items[0].a\[0\][0]");
        let any = encode_path(&steps);
        assert_eq!(any, r".items[].a\[0\][]");
        assert_eq!(
            any_element_term(&exists_term(&positioned)),
            Some(exists_term(&any))
        );
        // A value holding what reads as a position is the value's own.
        assert_eq!(
            any_element_term(&string_term(&positioned, "[0]")),
            Some(string_term(&any, "[0]"))
        );
        let PrefixLookup::Prefix(prefix) = string_prefix(&positioned, "x[1") else {
            panic!("a short prefix");
        };
        let PrefixLookup::Prefix(any_prefix) = string_prefix(&any, "x[1") else {
            panic!("a short prefix");
        };
        assert_eq!(any_element_term(&prefix), Some(any_prefix));
        // A path without positions, and a term of no path, have none.
        for term in [
            exists_term(&any),
            exists_term(".a"),
            UNINDEXED_TERM.to_owned(),
            "word".to_owned(),
        ] {
            assert_eq!(any_element_term(&term), None, "{term:?}");
        }
        // A position past the first has no positioned path; keys alone are
        // their own.
        assert_eq!(
            encode_positioned_path(&[PathStep::Key("a"), PathStep::At(1)]),
            None
        );
        assert_eq!(
            encode_positioned_path(&[PathStep::Key("a"), PathStep::Key("b")]),
            Some(".a.b".to_owned())
        );
        assert_eq!(encode_path(&[PathStep::At(3)]), "[]");
    }

    /// Files written today record the revision that writes positioned
    /// paths, or a lookup on them would read the `[]` terms needlessly.
    #[test]
    fn this_engine_writes_positioned_paths() {
        use crate::superfile::fts::analysis::{Analyzer, Stemmer, Stopwords, chain_revision};
        assert!(
            chain_revision(Analyzer::JsonPath, Stopwords::None, Stemmer::None)
                >= POSITIONS_REVISION
        );
        assert!(JsonPathTokenizer::default().positions);
    }

    /// A string written without an escape holds exactly the bare words its
    /// text splits into; one written with an escape is marked, since its
    /// value splits differently from its text.
    #[test]
    fn a_string_written_with_an_escape_is_marked() {
        let plain = r#"{"m":"Renewal due, now"}"#;
        let terms = paths(plain);
        assert!(!terms.contains(&escaped_term(".m")));
        let bare: BTreeSet<String> = StandardTokenizer.tokenize(plain).collect();
        for word in StandardTokenizer.tokenize("Renewal due, now") {
            assert!(bare.contains(&word), "{word}");
        }

        let escaped = r#"{"m":"a\nb","n":"\u0041x","o":"plain"}"#;
        let terms = paths(escaped);
        assert!(terms.contains(&escaped_term(".m")));
        assert!(terms.contains(&escaped_term(".n")));
        assert!(!terms.contains(&escaped_term(".o")));
        // The value is indexed unescaped all the same.
        assert!(terms.contains(&string_term(".m", "a\nb")));
        assert!(terms.contains(&string_term(".n", "Ax")));
        // And its words are not all bare words: why the mark is needed.
        let bare: BTreeSet<String> = StandardTokenizer.tokenize(escaped).collect();
        assert!(!bare.contains("b"));
    }

    #[test]
    fn a_string_starting_with_a_joining_character_is_marked() {
        // A combining vowel sign (alphabetic, and joined to what comes
        // before it), a zero-width joiner and an emoji modifier, each first.
        for first in ['\u{93f}', '\u{200d}', '\u{1f3fd}'] {
            let value = format!("{first}ab");
            let doc = format!(r#"{{"m":"{value}","o":"plain \u{{e9}}t\u{{e9}}"}}"#);
            let terms = paths(&doc);
            assert!(terms.contains(&escaped_term(".m")), "{first:?}");
            assert!(!terms.contains(&escaped_term(".o")), "{first:?}");
        }
        // Why: the value's own words are not all among the text's.
        let doc = "{\"m\":\"\u{93f}ab\"}";
        let bare: BTreeSet<String> = StandardTokenizer.tokenize(doc).collect();
        let value: Vec<String> = StandardTokenizer.tokenize("\u{93f}ab").collect();
        assert!(
            value.iter().any(|word| !bare.contains(word)),
            "{value:?} in {bare:?}"
        );
    }

    #[test]
    fn bare_words_are_the_standard_tokens_at_their_positions() {
        let doc = r#"{"Title":"Renewal due","n":3}"#;
        let mut standard = Vec::new();
        StandardTokenizer
            .tokenize_each_positioned(doc, &mut |t, p| standard.push((t.to_owned(), p)));
        let terms = all_terms(doc);
        let bare: Vec<(String, u64)> = terms
            .iter()
            .filter(|(t, _)| !is_path_term(t))
            .cloned()
            .collect();
        assert_eq!(bare, standard);
        // The path terms are numbered from 0 on their own.
        let path: Vec<u64> = terms
            .iter()
            .filter(|(t, _)| is_path_term(t))
            .map(|(_, p)| *p)
            .collect();
        assert_eq!(path, (0..path.len() as u64).collect::<Vec<_>>());
        // The query side is `standard`'s.
        let query: Vec<String> = JsonPathTokenizer::default()
            .tokenize("Renewal DUE")
            .collect();
        assert_eq!(query, vec!["renewal", "due"]);
    }

    #[test]
    fn keys_that_look_like_paths_cannot_forge_one() {
        // Each document holds the string `v` under a path that, spelled as a
        // dotted string, reads the same: they must all differ here.
        let docs = [
            r#"{"a":{"b":"v"}}"#,
            r#"{"a.b":"v"}"#,
            r#"{"a":{"b":{"":"v"}}}"#,
            r#"{"a\\":{"b":"v"}}"#,
            r#"{"a[]":"v"}"#,
            r#"{"a":["v"]}"#,
            r#"{"":{"a":{"b":"v"}}}"#,
            r#"{"a\u001fsv":"v"}"#,
            r#"{"a/b":"v"}"#,
        ];
        let string_terms: Vec<String> = docs
            .iter()
            .map(|doc| {
                // Under its `[]` path: an array's first element is written
                // under its positioned path too.
                let strings: Vec<String> = paths(doc)
                    .into_iter()
                    .filter(|t| t.ends_with(&format!("{SEP}{KIND_STRING}v")))
                    .filter(|t| any_element_term(t).is_none())
                    .collect();
                assert_eq!(strings.len(), 1, "{doc}: {strings:?}");
                strings.into_iter().next().expect("one")
            })
            .collect();
        let distinct: BTreeSet<&String> = string_terms.iter().collect();
        assert_eq!(distinct.len(), docs.len(), "{string_terms:?}");
        assert_eq!(
            string_terms[1],
            term(r".a\.b", KIND_STRING, "v"),
            "a dot in a key is escaped"
        );
        assert_eq!(string_terms[8], term(".a/b", KIND_STRING, "v"));
        assert_eq!(string_terms[7], term(r".a\usv", KIND_STRING, "v"));
        // Each term holds exactly two separators: the one opening it and
        // the one ending its path.
        for t in &string_terms {
            assert_eq!(t.matches(SEPARATOR).count(), 2, "{t:?}");
        }
    }

    #[test]
    fn the_path_encoding_matches_the_document_walk() {
        let doc = r#"{"a.b":{"":[{"c]":"v"}]}}"#;
        let path = encode_path(&[
            PathStep::Key("a.b"),
            PathStep::Key(""),
            PathStep::At(0),
            PathStep::Key("c]"),
        ]);
        assert_eq!(path, r".a\.b.[].c\]");
        assert!(path_set(doc).contains(&string_term(&path, "v")));
        assert!(path_set(doc).contains(&exists_term(&path)));
    }

    #[test]
    fn a_value_holding_the_separator_stays_in_its_path() {
        let doc = r#"{"x":"a\u001f.y\u001fsb"}"#;
        let set = path_set(doc);
        assert!(set.contains(&string_term(".x", "a\u{1f}.y\u{1f}sb")));
        // The prefix of strings under `.x` never reaches a path under it.
        let PrefixLookup::Prefix(prefix) = string_prefix(".x", "a") else {
            panic!("short prefix");
        };
        let under_y = term(".x.y", KIND_STRING, "a");
        assert!(!under_y.starts_with(&prefix));
        assert!(!exists_term(".x.y").starts_with(&prefix));
    }

    #[test]
    fn a_long_string_is_indexed_by_its_head() {
        let long = format!("{}é tail", "x".repeat(STRING_HEAD_BYTES - 1));
        assert!(long.len() > STRING_HEAD_BYTES);
        // `é` is two bytes and straddles the cap, so the head stops before it.
        let head = string_head(&long);
        assert_eq!(head, "x".repeat(STRING_HEAD_BYTES - 1));
        let doc = format!(r#"{{"k":"{long}"}}"#);
        assert!(path_set(&doc).contains(&string_term(".k", &long)));
        assert_eq!(string_term(".k", &long), term(".k", KIND_STRING, head));
        // A prefix longer than a head is the head of the strings it starts.
        assert_eq!(
            string_prefix(".k", &long),
            PrefixLookup::Exact(string_term(".k", &long))
        );
        let exact_cap = "y".repeat(STRING_HEAD_BYTES);
        assert_eq!(string_head(&exact_cap), exact_cap);
    }

    #[test]
    fn a_document_past_a_bound_is_marked() {
        let wide: String = format!(
            "{{{}}}",
            (0..OVER_CAP_KEYS)
                .map(|i| format!(r#""k{i}":"v{i}""#))
                .collect::<Vec<_>>()
                .join(",")
        );
        let terms = paths(&wide);
        // Past the bound a node keeps its presence and loses its value, and
        // is counted once as unindexed.
        let last = format!(".k{MAX_NODES}");
        assert!(terms.contains(&exists_term(".k0")));
        assert!(terms.contains(&string_term(".k0", "v0")));
        assert!(terms.contains(&exists_term(&last)));
        assert!(!terms.contains(&string_term(&last, &format!("v{MAX_NODES}"))));
        assert_eq!(terms.iter().filter(|t| *t == UNINDEXED_TERM).count(), 1);

        let deep = format!(
            "{}1{}",
            "[".repeat(MAX_DEPTH + 1),
            "]".repeat(MAX_DEPTH + 1)
        );
        let deep_terms = paths(&deep);
        assert_eq!(deep_terms.last().map(String::as_str), Some(UNINDEXED_TERM));
        // The node past the bound keeps its presence.
        assert!(deep_terms.contains(&exists_term(&"[]".repeat(MAX_DEPTH + 1))));
        let at_bound = format!("{}1{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
        assert!(!paths(&at_bound).contains(&UNINDEXED_TERM.to_owned()));

        let long_key = format!(r#"{{"{}":1}}"#, "k".repeat(MAX_TERM_BYTES));
        assert_eq!(paths(&long_key), vec![UNINDEXED_TERM.to_owned()]);
    }

    #[test]
    fn an_object_naming_a_key_twice_is_marked() {
        // Both values are indexed, and the document is marked once per
        // object that repeats a key, however often it repeats one.
        let twice = paths(r#"{"a":1,"a":{"b":2},"a":3,"c":{"d":1,"d":2}}"#);
        assert!(twice.contains(&exists_term(".a")));
        assert!(twice.contains(&exists_term(".a.b")));
        assert_eq!(twice.iter().filter(|t| *t == UNINDEXED_TERM).count(), 2);
        // The same key in two objects, or in an array's elements, is no repeat.
        for doc in [
            r#"{"a":{"k":1},"b":{"k":2}}"#,
            r#"[{"k":1},{"k":2}]"#,
            r#"{"k":{"k":{"k":1}}}"#,
        ] {
            assert!(!paths(doc).contains(&UNINDEXED_TERM.to_owned()), "{doc}");
        }
        // Past the listed keys, a repeat is still found, and a wide object
        // of distinct keys has none.
        let wide = |repeat: bool| {
            let mut keys: Vec<String> = (0..LISTED_KEYS * 4)
                .map(|k| format!(r#""k{k}":0"#))
                .collect();
            if repeat {
                keys.push(r#""k3":1"#.to_owned());
            }
            format!("{{{}}}", keys.join(","))
        };
        assert!(paths(&wide(true)).contains(&UNINDEXED_TERM.to_owned()));
        assert!(!paths(&wide(false)).contains(&UNINDEXED_TERM.to_owned()));
        // Keys equal once decoded are one key.
        assert!(paths(r#"{"a":1,"\u0061":2}"#).contains(&UNINDEXED_TERM.to_owned()));
    }

    #[test]
    fn broken_and_non_object_documents() {
        // Part way through an object: what was read is kept, and the
        // document is marked, since a lazy reader may still find a key.
        let broken = paths(r#"{"a":"x","b":"#);
        assert!(broken.contains(&string_term(".a", "x")));
        assert_eq!(broken.last().map(String::as_str), Some(UNINDEXED_TERM));
        // A root that is not a container has no path to step into.
        for doc in ["not json", "\"a string\"", "12", "true", "null", "", "   "] {
            assert!(paths(doc).is_empty(), "{doc:?}");
        }
        // A root array is indexed from its elements.
        assert!(path_set(r#"[{"a":1}]"#).contains(&exists_term("[].a")));
        // Duplicate keys: both values are indexed.
        let dup = path_set(r#"{"a":"x","a":"y"}"#);
        assert!(dup.contains(&string_term(".a", "x")));
        assert!(dup.contains(&string_term(".a", "y")));
        // Escapes are decoded as the JSON functions decode them.
        assert!(path_set(r#"{"k\u00e9":"caf\u00e9"}"#).contains(&string_term(".ké", "café")));
    }

    #[test]
    fn unicode_keys_and_values() {
        let set = path_set(r#"{"日本":{"ключ":"Ünïcode wörd 🎉"}}"#);
        assert!(set.contains(&string_term(".日本.ключ", "Ünïcode wörd 🎉")));
        assert!(!set.contains(&escaped_term(".日本.ключ")));
    }

    /// The path steps a generated path names: a key, or an array step.
    #[test]
    fn a_dictionary_lists_each_path_once() {
        let docs = [
            r#"{"a":{"b":1,"c":"x y"},"tags":["p",{"name":"q"}]}"#,
            r#"{"a":{"b":true},"a.b":null,"k\u001fz":"v"}"#,
            r#"{"z":"#,
        ];
        let mut terms = BTreeSet::new();
        for doc in docs {
            path_terms(doc, true, |t| {
                terms.insert(t.to_owned());
            });
            StandardTokenizer.tokenize_each_inline(doc, |t| {
                terms.insert(t.to_owned());
            });
        }
        let mut dict = TermDictBuilder::new();
        for column in ["doc", "other"] {
            for term in &terms {
                dict.insert(
                    &make_key(column, term),
                    DictEntry::Inline { doc_id: 0, tf: 1 },
                );
            }
        }
        let bytes = dict.finish();
        let dict = TermBlocks::open(&bytes).expect("open");
        let paths = dictionary_paths(&dict, "doc");
        let mut want: Vec<String> = [
            vec![Some("a")],
            vec![Some("a"), Some("b")],
            vec![Some("a"), Some("c")],
            vec![Some("a.b")],
            vec![Some("tags")],
            vec![Some("tags"), None],
            vec![Some("tags"), None, Some("name")],
            vec![Some("k\u{1f}z")],
        ]
        .iter()
        .map(|v| {
            let v: Vec<Option<String>> = v.iter().map(|s| s.map(str::to_owned)).collect();
            encode_path(&steps(&v))
        })
        .collect();
        want.sort();
        assert_eq!(paths, want);
        assert!(dictionary_paths(&dict, "missing").is_empty());
    }

    #[test]
    fn a_decoded_path_rejects_what_no_encoding_writes() {
        for bad in ["a", ".a[", ".a[x]", ".a]", ".a\\x", ".a\u{1f}"] {
            assert_eq!(decode_path(bad), None, "{bad:?}");
        }
        assert_eq!(decode_path(""), Some(Vec::new()));
        assert_eq!(decode_path("."), Some(vec![Some(String::new())]));
    }

    fn steps(v: &[Option<String>]) -> Vec<PathStep<'_>> {
        v.iter()
            .map(|s| s.as_deref().map_or(PathStep::At(0), PathStep::Key))
            .collect()
    }

    proptest! {
        /// No `standard` token is a path term, so the two namespaces never
        /// meet whatever the text.
        #[test]
        fn no_standard_token_is_a_path_term(text in "\\PC{0,64}|[\\x00-\\x7f]{0,64}") {
            StandardTokenizer.tokenize_each_inline(&text, |t| {
                assert!(!is_path_term(t), "{t:?} from {text:?}");
            });
        }

        /// Two distinct key paths never share an encoded path.
        #[test]
        fn distinct_paths_encode_distinctly(
            a in proptest::collection::vec(proptest::option::of("[a.\\[\\]\\\\\u{1f}]{0,4}"), 1..4),
            b in proptest::collection::vec(proptest::option::of("[a.\\[\\]\\\\\u{1f}]{0,4}"), 1..4),
        ) {
            let (sa, sb) = (steps(&a), steps(&b));
            prop_assert_eq!(sa == sb, encode_path(&sa) == encode_path(&sb));
            prop_assert!(!encode_path(&sa).contains(SEPARATOR));
            prop_assert_eq!(decode_path(&encode_path(&sa)), Some(a));
        }
    }
}
