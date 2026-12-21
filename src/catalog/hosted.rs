// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Preview operations of Infino Cloud, and the types they take and return.
//!
//! Every method here is served by the hosted service only: called on a local
//! connection (a path, a bucket, `memory://`) it returns
//! [`InfinoError::Unsupported`]. They come in two groups:
//!
//! - **Agent operations** ([`find`](Connection::find),
//!   [`validate`](Connection::validate), [`join_keys`](Connection::join_keys),
//!   [`table_card`](Connection::table_card),
//!   [`prompt_cards`](Connection::prompt_cards),
//!   [`sub_agent`](Connection::sub_agent),
//!   [`graph_expand`](Connection::graph_expand),
//!   [`graph_facts`](Connection::graph_facts)). The account needs the agent
//!   APIs enabled; until then the service answers 403.
//! - **Load operations** ([`load`](Connection::load),
//!   [`load_status`](Connection::load_status),
//!   [`load_plan_status`](Connection::load_plan_status),
//!   [`cancel_load`](Connection::cancel_load), [`sync`](Connection::sync)):
//!   the service reads files from a source and writes them into a table.
//!
//! The routes behind them are in preview, so the response types tolerate
//! fields this version does not know, and values the service names (a load's
//! state, a file format) are carried as strings rather than closed enums.

use std::{borrow::Cow, collections::BTreeMap};

use serde::{Deserialize, Deserializer, Serialize, de::DeserializeOwned};
#[cfg(feature = "remote")]
use serde_json::json;
use serde_json::{Map, Value};

#[cfg(feature = "remote")]
use super::CatalogStore;
use super::Connection;
use crate::InfinoError;

/// The status of an answer that reports and starts nothing.
const STATUS_OK: u16 = 200;

/// The status of an answer to a request that started or is stopping work.
pub(crate) const STATUS_ACCEPTED: u16 = 202;

/// The refusal a preview operation gives on a connection that is not hosted.
fn cloud_only(op: &str) -> InfinoError {
    InfinoError::Unsupported(format!(
        "{op} is not available on a local connection; it needs an Infino Cloud connection"
    ))
}

/// Forward a preview operation to the hosted transport, or refuse it on a
/// local connection. The arguments are listed so a build without the
/// `remote` feature, which can only refuse, still uses them.
macro_rules! on_cloud {
    ($self:ident, $op:literal, $c:ident => $call:expr; $($arg:ident),*) => {{
        #[cfg(feature = "remote")]
        if let CatalogStore::Remote($c) = &$self.inner.store {
            return $call;
        }
        let _ = ($(&$arg,)*);
        Err(cloud_only($op))
    }};
}

/// Chainable setters for optional fields that hold one value. A field
/// written `field: Type` takes anything that converts to the type (a `&str`
/// for a `String`); one written `field = Type` takes the type itself, which
/// a number needs for a bare literal to infer.
macro_rules! setters {
    () => {};
    ($(#[$doc:meta])* $name:ident => $field:ident: $ty:ty, $($rest:tt)*) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(mut self, value: impl Into<$ty>) -> Self {
            self.$field = Some(value.into());
            self
        }
        setters! { $($rest)* }
    };
    ($(#[$doc:meta])* $name:ident => $field:ident = $ty:ty, $($rest:tt)*) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(mut self, value: $ty) -> Self {
            self.$field = Some(value);
            self
        }
        setters! { $($rest)* }
    };
}

/// Chainable setters for optional fields that hold a list of names.
macro_rules! list_setters {
    ($($(#[$doc:meta])* $name:ident => $field:ident),* $(,)?) => {
        $(
            $(#[$doc])*
            #[must_use]
            pub fn $name<S: Into<String>>(mut self, values: impl IntoIterator<Item = S>) -> Self {
                self.$field = Some(values.into_iter().map(Into::into).collect());
                self
            }
        )*
    };
}

/// Read a field that has a default, taking an explicit `null` as that
/// default. The routes are in preview, and a `null` where a list or a count
/// is expected should not fail the whole answer.
fn null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer).map(Option::unwrap_or_default)
}

/// A value the service names, carried as its string so one this version does
/// not know still reads back and can still be sent.
macro_rules! string_type {
    ($(#[$doc:meta])* $name:ident { $($(#[$cdoc:meta])* $const:ident = $value:literal),* $(,)? }) => {
        $(#[$doc])*
        #[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(Cow<'static, str>);

        impl $name {
            $(
                $(#[$cdoc])*
                pub const $const: Self = Self(Cow::Borrowed($value));
            )*

            /// Any value, including one this version does not name.
            pub fn new(value: impl Into<String>) -> Self {
                Self(Cow::Owned(value.into()))
            }

            /// The value as the service spells it.
            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self::new(value)
            }
        }
    };
}

// ---------------------------------------------------------------------------
// find
// ---------------------------------------------------------------------------

/// The optional parts of a [`Connection::find`] call.
///
/// Like the other option types here, it is only ever sent, so reading one
/// from JSON refuses a field it does not name instead of dropping it.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct FindOptions {
    /// Columns returned beside each line, so the caller can place it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projection: Option<Vec<String>>,
    /// A column whose distinct values group the line counts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub group_by: Option<String>,
    /// An integer column holding each row's first line in its source.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line_base: Option<String>,
    /// Match regardless of letter case.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ignore_case: Option<bool>,
    /// Lines returned at most; 0 returns the counts alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub limit: Option<u32>,
    /// Rerank the lines for a question before they come back.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rerank: Option<Rerank>,
}

impl FindOptions {
    /// No options: the service's defaults.
    pub fn new() -> Self {
        Self::default()
    }

    list_setters! {
        /// Set the columns returned beside each line.
        with_projection => projection,
    }

    setters! {
        /// Set the column whose values group the line counts.
        with_group_by => group_by: String,
        /// Set the column holding each row's first line in its source.
        with_line_base => line_base: String,
        /// Set whether letter case is ignored.
        with_ignore_case => ignore_case: bool,
        /// Set the most lines returned.
        with_limit => limit = u32,
        /// Ask for the lines to be reranked for a question.
        with_rerank => rerank: Rerank,
    }
}

/// A request to rerank rows for a question with the service's grading model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct Rerank {
    /// The question the rows are meant to answer.
    pub question: String,
    /// Rows to return, best first.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub k: Option<u32>,
}

impl Rerank {
    /// Rerank for `question`.
    pub fn new(question: impl Into<String>) -> Self {
        Self {
            question: question.into(),
            k: None,
        }
    }

    setters! {
        /// Set how many rows come back.
        with_k => k = u32,
    }
}

/// What [`Connection::find`] found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FindResult {
    /// Matched lines in all, before the limit.
    pub total: u64,
    /// Whether `lines` holds fewer than `total`.
    pub truncated: bool,
    /// The first matched lines, up to the limit.
    pub lines: Vec<FoundLine>,
    /// Distinct values of the group column among the matches.
    pub groups_total: u64,
    /// Line counts per group; empty when no group column was named.
    #[serde(default, deserialize_with = "null_default")]
    pub groups: Vec<FoundGroup>,
}

/// One matched line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FoundLine {
    /// The projected columns' values, by name.
    pub columns: Map<String, Value>,
    /// The line's position within its row's text, counted from 0.
    pub line_index: u64,
    /// The line's own number in the source, when the rows carry one.
    pub file_line: Option<i64>,
    /// The line, cut to an excerpt around the literal when it is long.
    pub line: String,
}

/// Lines per distinct value of the group column.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct FoundGroup {
    /// The group's value: a string, a number, a boolean or null.
    pub value: Value,
    /// Matched lines in the group.
    pub lines: u64,
}

// ---------------------------------------------------------------------------
// validate
// ---------------------------------------------------------------------------

/// The verdict of [`Connection::validate`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Validation {
    /// Whether the result would be accepted as the answer to the question.
    pub valid: bool,
    /// Which check decided: `no_rows`, `aggregate`, `anchors`, `unchecked`
    /// or `graded`.
    pub check: String,
    /// The terms read off the question that a result is held to.
    pub anchors: Vec<String>,
    /// How many rows the request held.
    pub rows: u64,
    /// What is wrong, when the result is not valid.
    pub reason: Option<String>,
    /// The anchors that occur nowhere in the searched column.
    #[serde(default, deserialize_with = "null_default")]
    pub absent: Vec<String>,
    /// A statement to run instead, when the service has one to offer.
    pub suggestion: Option<String>,
    /// For an aggregate over a grouped search: the column grouped by.
    pub group_column: Option<String>,
    /// The facts about each group the rows name.
    #[serde(default, deserialize_with = "null_default")]
    pub groups: Vec<GroupFacts>,
    /// What an aggregate's totals measure.
    pub note: Option<String>,
}

/// The facts about one group of an aggregate a validation looked at.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GroupFacts {
    /// The group's value: any JSON scalar.
    pub value: Value,
    /// The source's whole length in lines, when rows are spans over one.
    pub file_lines: Option<i64>,
    /// Lines of the source holding each search term, by term.
    #[serde(default, deserialize_with = "null_default")]
    pub term_lines: BTreeMap<String, u64>,
}

// ---------------------------------------------------------------------------
// join_keys
// ---------------------------------------------------------------------------

/// The joins [`Connection::join_keys`] found among the named tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct JoinKeys {
    /// Every join among the tables, referencing table first.
    pub joins: Vec<JoinKey>,
    /// Pairs of tables the request spans.
    pub pairs: u64,
    /// Pairs counted on the data by this call.
    pub counted: u64,
    /// Tokens the proposing model used on this call; 0 when none ran.
    pub model_tokens: u64,
}

/// One join between two tables, ready to write.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct JoinKey {
    /// The referencing table.
    pub from_table: String,
    /// The referencing column.
    pub from_column: String,
    /// The referenced table.
    pub to_table: String,
    /// The referenced column.
    pub to_column: String,
    /// The `ON` clause, with the tables as qualifiers.
    pub predicate: String,
    /// Share of the referencing side's distinct values found on the other.
    pub inclusion: f64,
    /// Share of the referenced side's distinct values the referencing side
    /// uses.
    pub coverage: f64,
    /// Whether a statement counted the shares, or they were estimated.
    pub verified: bool,
    /// The SQL over `from_column` the values meet through, if any.
    pub from_expression: Option<String>,
    /// The SQL over `to_column` the values meet through, if any.
    pub to_expression: Option<String>,
}

// ---------------------------------------------------------------------------
// table_card / prompt_cards
// ---------------------------------------------------------------------------

/// The optional parts of a [`Connection::table_card`] call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct TableCardOptions {
    /// The card tier: `lean` (the default) or `enriched`.
    pub tier: Option<String>,
    /// What the caller is asking; the columns it needs are listed first.
    pub question: Option<String>,
    /// List this many columns whole and the rest as name families.
    pub whole: Option<u32>,
    /// With `whole`: the most name families listed.
    pub families: Option<u32>,
    /// Look columns up by name; `*` matches any run of characters.
    pub pattern: Option<String>,
    /// The most entries a `pattern` or `question` lookup lists.
    pub limit: Option<u32>,
}

impl TableCardOptions {
    /// No options: the lean card as stored.
    pub fn new() -> Self {
        Self::default()
    }

    setters! {
        /// Set the card tier.
        with_tier => tier: String,
        /// Set the question the card is laid out for.
        with_question => question: String,
        /// Set how many columns are listed whole.
        with_whole => whole = u32,
        /// Set the most name families listed.
        with_families => families = u32,
        /// Set the column-name pattern.
        with_pattern => pattern: String,
        /// Set the most entries listed.
        with_limit => limit = u32,
    }
}

/// A table's stored card, as [`Connection::table_card`] returns it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct TableCardRecord {
    /// The card: the table's schema with index roles, per-column statistics
    /// and sample rows, as the service's JSON.
    pub card: Value,
    /// When the card was last found describing its table, in milliseconds
    /// since the Unix epoch.
    pub built_ms: u64,
    /// The table's footprint on storage in bytes when the card was built.
    pub storage_bytes: u64,
    /// Which tier the record holds: `lean` or `enriched`.
    pub tier: Option<String>,
    /// The version of the card format the record was written under.
    #[serde(default, deserialize_with = "null_default")]
    pub card_version: u32,
    /// Whether the build took value samples of the key-like columns.
    #[serde(default, deserialize_with = "null_default")]
    pub sketched: bool,
    /// When the build that wrote the card began reading the table.
    pub scanned_ms: Option<u64>,
    /// The bytes the table is billed storage on, when they are metered.
    pub logical_bytes: Option<u64>,
    /// How many entries a `pattern` lookup matched in all.
    pub matched: Option<u64>,
    /// A note the service adds to the answer, when it has one.
    pub note: Option<String>,
    /// Whether the table's rows can be read a page at a time.
    #[serde(default, deserialize_with = "null_default")]
    pub pages: bool,
    /// How the enriched tier's descriptions were produced.
    pub enrichment: Option<Value>,
    /// Value samples of the table's key-like columns; the lean tier only.
    #[serde(default, deserialize_with = "null_default")]
    pub sketches: Vec<Value>,
    /// Where a synced table stood when the card was last checked.
    pub sync_mark: Option<Value>,
}

/// The optional parts of a [`Connection::prompt_cards`] call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct PromptCardsOptions {
    /// The card tier: `lean` (the default) or `enriched`.
    pub tier: Option<String>,
    /// What the caller is asking; the cards are ranked for it.
    pub question: Option<String>,
    /// With no question: one line per table instead of its card.
    pub overview: Option<bool>,
}

impl PromptCardsOptions {
    /// No options: the lean cards as stored.
    pub fn new() -> Self {
        Self::default()
    }

    setters! {
        /// Set the card tier.
        with_tier => tier: String,
        /// Set the question the cards are ranked for.
        with_question => question: String,
        /// Set whether each table comes as one line.
        with_overview => overview: bool,
    }
}

/// Several tables' cards rendered as text for a prompt, as
/// [`Connection::prompt_cards`] returns them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct PromptCards {
    /// The database the cards describe.
    pub database: String,
    /// The richest tier that rendered.
    pub tier: String,
    /// The cards as JSON text, ready to place in a prompt.
    pub cards: String,
    /// The tables' search vocabulary as text; empty when they have none.
    pub vocabulary: String,
    /// The tables whose cards `cards` shows, best first.
    pub shown: Vec<String>,
    /// The tables `cards` names in a line each, without their cards.
    pub listed: Vec<String>,
    /// The tables asked for that have no card yet.
    pub missing: Vec<String>,
    /// Whether the cards were ranked for the question.
    pub ranked: bool,
    /// Whether the ranking was made by the service's grading model.
    pub graded: bool,
    /// The note that goes under the question when the cards are ranked.
    pub note: Option<String>,
}

// ---------------------------------------------------------------------------
// sub_agent
// ---------------------------------------------------------------------------

/// The optional parts of a [`Connection::sub_agent`] call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[non_exhaustive]
pub struct SubAgentOptions {
    /// The one table the question is about.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub table: Option<String>,
    /// The tables the question is about, when it is about several.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tables: Option<Vec<String>>,
    /// The columns a fact carries beside the text and the score.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub projection: Option<Vec<String>>,
    /// Facts returned at most; 10 when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub k: Option<u32>,
    /// Compose a written answer from the facts as well.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub answer: Option<bool>,
    /// Text shown to the model beside the question and not part of it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    /// Rows the caller already holds, to write the answer from; the
    /// retrieval does not run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub facts: Option<Vec<Fact>>,
    /// Return the whole conversation beside the facts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub include_transcript: Option<bool>,
    /// Fewer model turns than the service allows.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_turns: Option<u32>,
    /// A shorter wall-clock budget than the service allows, in seconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_wall_secs: Option<u64>,
    /// The label of a playbook of learned notes for the sub-agent to read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub playbook: Option<String>,
}

impl SubAgentOptions {
    /// No options: every table in scope, the service's defaults.
    pub fn new() -> Self {
        Self::default()
    }

    list_setters! {
        /// Set the tables the question is about.
        with_tables => tables,
        /// Set the columns each fact carries.
        with_projection => projection,
    }

    setters! {
        /// Set the one table the question is about.
        with_table => table: String,
        /// Set the most facts returned.
        with_k => k = u32,
        /// Set whether a written answer is composed.
        with_answer => answer: bool,
        /// Set the text shown to the model beside the question.
        with_context => context: String,
        /// Set the rows to write the answer from.
        with_facts => facts: Vec<Fact>,
        /// Set whether the conversation is returned.
        with_include_transcript => include_transcript: bool,
        /// Set the most model turns.
        with_max_turns => max_turns = u32,
        /// Set the wall-clock budget in seconds.
        with_max_wall_secs => max_wall_secs = u64,
        /// Set the playbook label.
        with_playbook => playbook: String,
    }
}

/// One fact: a row a query returned, with the table it came from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Fact {
    /// The row's cells by column name.
    pub row: Map<String, Value>,
    /// The table the row belongs to, when the query searched one table.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub table: Option<String>,
}

impl Fact {
    /// A fact holding `row`.
    pub fn new(row: Map<String, Value>) -> Self {
        Self { row, table: None }
    }

    setters! {
        /// Set the table the row belongs to.
        with_table => table: String,
    }
}

/// What [`Connection::sub_agent`] returns: the facts and what produced them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SubAgentAnswer {
    /// The top rows of the query that validated.
    pub facts: Vec<Fact>,
    /// How much of what the query returned `facts` holds.
    pub coverage: Coverage,
    /// How the run ended: `answered`, `turn_cap`, `wall_cap`, `error` or
    /// `escalated`.
    pub terminate: String,
    /// Model turns the run took.
    pub turns: u64,
    /// Times a query or an answer was sent back to the model.
    pub retries: u64,
    /// Tokens the run's model calls consumed, which the call is billed on.
    pub inference_tokens: u64,
    /// The query the facts came from.
    pub statement: Option<String>,
    /// The written answer, when one was asked for.
    pub answer: Option<String>,
    /// Why the run ended without facts, when it did.
    pub error: Option<String>,
    /// Tables in scope the sub-agent was not shown.
    #[serde(default, deserialize_with = "null_default")]
    pub left_out: Vec<String>,
    /// The conversation, when it was asked for.
    pub transcript: Option<Vec<Value>>,
}

/// How much of what a sub-agent's query returned the answer holds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Coverage {
    /// Rows the query returned in all.
    pub rows_total: u64,
    /// Rows in `facts`.
    pub rows_returned: u64,
    /// Whether rows were left out.
    pub truncated: bool,
    /// What ordered the facts, when the query's own order did not.
    pub ranker: Option<String>,
    /// What composing the written answer did, as the service's JSON.
    pub answer: Option<Value>,
    /// What the pass that re-points citations did, as the service's JSON.
    pub repoint: Option<Value>,
    /// What the grading pass over the candidates did, as the service's JSON.
    pub triage: Option<Value>,
}

// ---------------------------------------------------------------------------
// graph_expand / graph_facts
// ---------------------------------------------------------------------------

/// What [`Connection::graph_expand`] reached from the given rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GraphExpansion {
    /// The other tables reached and their rows, one entry per table.
    pub connected: Vec<Connected>,
    /// How many of the given rows seeded the walk.
    pub seeds: u64,
    /// The facts the graph holds for the given rows.
    #[serde(default, deserialize_with = "null_default")]
    pub facts: Vec<ConnectedFact>,
    /// Why nothing was reached, when nothing was.
    pub note: Option<String>,
}

/// The rows of one table a graph expansion reached, strongest first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Connected {
    /// The table reached.
    pub table: String,
    /// Its rows, each a JSON object of column name to cell value.
    pub rows: Vec<Map<String, Value>>,
}

/// A fact the graph carries back with a result: subject, relation, object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ConnectedFact {
    /// What the fact is about.
    pub subject: String,
    /// How the subject relates to the object.
    pub relation: String,
    /// What the subject is related to.
    pub object: String,
    /// The table it was read from.
    pub table: String,
    /// How it came back: `row`, `name` or `query`.
    pub via: String,
    /// The document it was read from, when its table names documents.
    pub document: Option<String>,
    /// What the text gives with the fact: a section, a date, an amount.
    pub qualifiers: Option<String>,
}

/// The rows of a [`Connection::graph_facts`] statement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct GraphFacts {
    /// The statement's rows, each a JSON object of column name to value.
    pub rows: Vec<Map<String, Value>>,
    /// Why there are no rows, when the service has no graph to read.
    pub note: Option<String>,
}

// ---------------------------------------------------------------------------
// load
// ---------------------------------------------------------------------------

string_type! {
    /// The format a load's source files are written in.
    ///
    /// The constants are the published formats. The service may accept
    /// others: [`LoadFormat::new`] carries any value, and a value this
    /// version does not name still reads back from a status.
    LoadFormat {
        /// Apache Parquet; what the service assumes when no format is named.
        PARQUET = "parquet",
        /// Apache ORC.
        ORC = "orc",
        /// Newline-delimited JSON, one object per line.
        NDJSON = "ndjson",
        /// Delimited text.
        CSV = "csv",
        /// An Apache Iceberg table.
        ICEBERG = "iceberg",
        /// An Elasticsearch or OpenSearch snapshot repository.
        ELASTICSEARCH_SNAPSHOT = "elasticsearch_snapshot",
        /// A Delta Lake table.
        DELTA = "delta",
        /// Let the service tell the format from the files.
        AUTO = "auto",
    }
}

string_type! {
    /// Where a load stands.
    LoadState {
        /// Accepted; its source is still being read to check it.
        ADMITTING = "admitting",
        /// Waiting to start.
        PENDING = "pending",
        /// Rows are being committed.
        RUNNING = "running",
        /// A cancel was asked for; it stops at its next commit.
        CANCELLING = "cancelling",
        /// Stopped; it can be resumed.
        STOPPED = "stopped",
        /// Every row is committed.
        SUCCEEDED = "succeeded",
        /// A synced table matches its source.
        SYNCED = "synced",
        /// Failed for good; the status says why.
        FAILED = "failed",
        /// A state the service could not name.
        UNKNOWN = "unknown",
    }
}

/// Where a load's source files are.
///
/// Build one with [`bucket`](Self::bucket), [`public_s3`](Self::public_s3)
/// or [`prefix`](Self::prefix).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadSource {
    /// Which form this is: `bucket`, `public_s3` or `prefix`.
    pub kind: String,
    /// The bucket's name, for a `bucket` or `public_s3` source.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bucket: Option<String>,
    /// The key prefix the files sit under.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prefix: Option<String>,
    /// The bucket's region, for a `public_s3` source.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// The customer-managed key a `bucket` source's objects are encrypted
    /// under, as the service's JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encryption: Option<Value>,
    /// Fields this version does not name; sent and read back as they are.
    /// A key that names one of the fields above is refused by
    /// [`Connection::load`] with [`InfinoError::Config`]: set the field.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl LoadSource {
    fn of_kind(kind: &str) -> Self {
        Self {
            kind: kind.to_string(),
            bucket: None,
            prefix: None,
            region: None,
            encryption: None,
            extra: Map::new(),
        }
    }

    /// Your own bucket, on the same cloud as the service: the files are read
    /// where they are.
    pub fn bucket(bucket: impl Into<String>, prefix: impl Into<String>) -> Self {
        Self {
            bucket: Some(bucket.into()),
            prefix: Some(prefix.into()),
            ..Self::of_kind("bucket")
        }
    }

    /// A public AWS S3 bucket, read without credentials.
    pub fn public_s3(
        bucket: impl Into<String>,
        prefix: impl Into<String>,
        region: impl Into<String>,
    ) -> Self {
        Self {
            bucket: Some(bucket.into()),
            prefix: Some(prefix.into()),
            region: Some(region.into()),
            ..Self::of_kind("public_s3")
        }
    }

    /// Files already staged in the database's own storage, under `prefix`.
    pub fn prefix(prefix: impl Into<String>) -> Self {
        Self {
            prefix: Some(prefix.into()),
            ..Self::of_kind("prefix")
        }
    }

    setters! {
        /// Set the customer-managed key the bucket's objects are encrypted
        /// under.
        with_encryption => encryption: Value,
    }
}

/// A load: read the files at `source` and write their rows into a table.
///
/// Only the source is required. Build one with [`LoadRequest::new`] and the
/// `with_*` setters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadRequest {
    /// Where the source files are.
    pub source: LoadSource,
    /// The table to load. Unset, one table is loaded per folder under the
    /// source.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub table: Option<String>,
    /// The format of the source files; Parquet when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<LoadFormat>,
    /// The full-text indexes to build; every text column when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fts: Option<Vec<LoadFts>>,
    /// The embedding column to build.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embed: Option<LoadEmbed>,
    /// Build no embedding column.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_embed: Option<bool>,
    /// Build no text index.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub no_fts: Option<bool>,
    /// Make every check a load is accepted by and write nothing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_run: Option<bool>,
    /// Continue a stopped load from its checkpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume: Option<bool>,
    /// Keep the table matching the files in its source.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sync: Option<bool>,
    /// Source columns to carry into the table; every column when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub columns: Option<Vec<String>>,
    /// Text columns kept as their text and never parsed as JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text_columns: Option<Vec<String>>,
    /// File-name patterns choosing which files under the source are read.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub key_patterns: Option<Vec<String>>,
    /// Documentation files to read for the table's context.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub docs: Option<Vec<String>>,
    /// What to do when the table exists: `refuse` (the default), `append`
    /// or `replace`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub if_exists: Option<String>,
    /// What becomes of a half-built table when the load fails or is
    /// cancelled: `keep` (the default) or `drop`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub on_failure: Option<String>,
    /// What a sync pass does when a column's source type changed in a way
    /// no cast survives: `rewrite` (the default) or `fail`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub on_type_drift: Option<String>,
    /// How many parts the load is split into; the service chooses when
    /// unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parts: Option<u32>,
    /// How the load sizes its commits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch: Option<LoadBatch>,
    /// Split one long text column into chunks before indexing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk: Option<LoadChunk>,
    /// How a delimited-text source is written.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub csv: Option<LoadCsv>,
    /// Who is mailed when the load ends.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub notify: Option<LoadNotify>,
    /// Columns whose values come from where each file sits, as the
    /// service's JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path_columns: Option<Value>,
    /// Which files are read, by the values of their path columns, as the
    /// service's JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path_filter: Option<Value>,
    /// Which index of a snapshot repository to load, as the service's JSON.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub snapshot: Option<Value>,
    /// Fields this version does not name; sent and read back as they are.
    /// A key that names one of the fields above is refused by
    /// [`Connection::load`] with [`InfinoError::Config`]: set the field.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl LoadRequest {
    /// A load of the files at `source`, with the service's defaults.
    pub fn new(source: LoadSource) -> Self {
        Self {
            source,
            table: None,
            format: None,
            fts: None,
            embed: None,
            no_embed: None,
            no_fts: None,
            dry_run: None,
            resume: None,
            sync: None,
            columns: None,
            text_columns: None,
            key_patterns: None,
            docs: None,
            if_exists: None,
            on_failure: None,
            on_type_drift: None,
            parts: None,
            batch: None,
            chunk: None,
            csv: None,
            notify: None,
            path_columns: None,
            path_filter: None,
            snapshot: None,
            extra: Map::new(),
        }
    }

    list_setters! {
        /// Set the source columns carried into the table.
        with_columns => columns,
        /// Set the text columns kept as their text.
        with_text_columns => text_columns,
        /// Set the file-name patterns that choose the files read.
        with_key_patterns => key_patterns,
        /// Set the documentation files read for the table's context.
        with_docs => docs,
    }

    setters! {
        /// Set the table to load.
        with_table => table: String,
        /// Set the format of the source files.
        with_format => format: LoadFormat,
        /// Set the full-text indexes to build.
        with_fts => fts: Vec<LoadFts>,
        /// Set the embedding column to build.
        with_embed => embed: LoadEmbed,
        /// Set whether the embedding column is left out.
        with_no_embed => no_embed: bool,
        /// Set whether the text indexes are left out.
        with_no_fts => no_fts: bool,
        /// Set whether the load is only checked.
        with_dry_run => dry_run: bool,
        /// Set whether a stopped load is continued.
        with_resume => resume: bool,
        /// Set whether the table is kept matching its source.
        with_sync => sync: bool,
        /// Set what happens when the table exists.
        with_if_exists => if_exists: String,
        /// Set what becomes of a half-built table.
        with_on_failure => on_failure: String,
        /// Set what a sync pass does on a lossy type change.
        with_on_type_drift => on_type_drift: String,
        /// Set how many parts the load is split into.
        with_parts => parts = u32,
        /// Set how the load sizes its commits.
        with_batch => batch: LoadBatch,
        /// Set how a long text column is split into chunks.
        with_chunk => chunk: LoadChunk,
        /// Set how a delimited-text source is written.
        with_csv => csv: LoadCsv,
        /// Set who is mailed when the load ends.
        with_notify => notify: LoadNotify,
        /// Set the columns taken from where each file sits.
        with_path_columns => path_columns: Value,
        /// Set the conditions on path columns that choose the files read.
        with_path_filter => path_filter: Value,
        /// Set which index of a snapshot repository is loaded.
        with_snapshot => snapshot: Value,
    }
}

/// A full-text index on one column of a loaded table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadFts {
    /// The text column to index for keyword search.
    pub column: String,
    /// The analyzer the index is built with; `standard` when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub analyzer: Option<String>,
}

impl LoadFts {
    /// An index on `column`.
    pub fn new(column: impl Into<String>) -> Self {
        Self {
            column: column.into(),
            analyzer: None,
        }
    }

    setters! {
        /// Set the analyzer.
        with_analyzer => analyzer: String,
    }
}

/// The embedding column of a loaded table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadEmbed {
    /// The name of the embedding column to create.
    pub column: String,
    /// The text columns whose values are joined and embedded.
    pub source: Vec<String>,
}

impl LoadEmbed {
    /// An embedding column named `column`, made from the `source` columns.
    pub fn new<S: Into<String>>(
        column: impl Into<String>,
        source: impl IntoIterator<Item = S>,
    ) -> Self {
        Self {
            column: column.into(),
            source: source.into_iter().map(Into::into).collect(),
        }
    }
}

/// How a load sizes its commits. Every field falls back to the service's
/// default.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadBatch {
    /// The stored bytes a commit aims for, in MiB.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub commit_target_mb: Option<u64>,
    /// The most rows one commit holds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_rows_per_commit: Option<u64>,
    /// Commits between the table optimizations a run interleaves.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimize_every_commits: Option<u64>,
}

impl LoadBatch {
    /// The service's defaults.
    pub fn new() -> Self {
        Self::default()
    }

    setters! {
        /// Set the stored bytes a commit aims for, in MiB.
        with_commit_target_mb => commit_target_mb = u64,
        /// Set the most rows one commit holds.
        with_max_rows_per_commit => max_rows_per_commit = u64,
        /// Set the commits between table optimizations.
        with_optimize_every_commits => optimize_every_commits = u64,
    }
}

/// Split one long text column into chunks before indexing, so a hit lands
/// on a passage and not on a whole document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadChunk {
    /// The text column to split.
    pub column: String,
    /// The most embedding-model tokens a chunk may hold.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Tokens each chunk repeats from the end of the one before.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlap_tokens: Option<u32>,
    /// Treat the text as Markdown and split along its headings first.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub markdown: Option<bool>,
    /// The column numbering each row's chunks from 0.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index_column: Option<String>,
    /// The column naming each row's file, whose extension says how the
    /// text is cut.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path_column: Option<String>,
    /// Columns kept whole on each row's first chunk only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub first_chunk_only: Option<Vec<String>>,
}

impl LoadChunk {
    /// Split `column` with the service's defaults.
    pub fn new(column: impl Into<String>) -> Self {
        Self {
            column: column.into(),
            max_tokens: None,
            overlap_tokens: None,
            markdown: None,
            index_column: None,
            path_column: None,
            first_chunk_only: None,
        }
    }

    list_setters! {
        /// Set the columns kept on each row's first chunk only.
        with_first_chunk_only => first_chunk_only,
    }

    setters! {
        /// Set the most tokens a chunk may hold.
        with_max_tokens => max_tokens = u32,
        /// Set the tokens each chunk repeats from the one before.
        with_overlap_tokens => overlap_tokens = u32,
        /// Set whether the text is split as Markdown.
        with_markdown => markdown: bool,
        /// Set the column numbering each row's chunks.
        with_index_column => index_column: String,
        /// Set the column naming each row's file.
        with_path_column => path_column: String,
    }
}

/// How a delimited-text source is written. Every field defaults to RFC
/// 4180's.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadCsv {
    /// The one character between fields; `,` when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub delimiter: Option<String>,
    /// The one character that quotes a field; `"` when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quote: Option<String>,
    /// Whether the first record names the columns; yes when unset.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub header: Option<bool>,
}

impl LoadCsv {
    /// RFC 4180's defaults.
    pub fn new() -> Self {
        Self::default()
    }

    setters! {
        /// Set the character between fields.
        with_delimiter => delimiter: String,
        /// Set the character that quotes a field.
        with_quote => quote: String,
        /// Set whether the first record names the columns.
        with_header => header: bool,
    }
}

/// Who is mailed when a load ends.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadNotify {
    /// The address the mail goes to; it must be confirmed for the account.
    pub email: String,
    /// A page the mail links to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub link: Option<String>,
}

impl LoadNotify {
    /// Mail `email` when the load ends.
    pub fn new(email: impl Into<String>) -> Self {
        Self {
            email: email.into(),
            link: None,
        }
    }

    setters! {
        /// Set the page the mail links to.
        with_link => link: String,
    }
}

/// What [`Connection::load`] is answered with, by what the request asked.
///
/// The service tells a dry run from a load that was started by the status
/// it answers with, and the answer is read by that status: a dry run's
/// answer never reads as an accepted load, whatever fields it carries.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
#[non_exhaustive]
pub enum LoadSubmitted {
    /// The request named no table: its plan, which loads one table per
    /// folder found under the source.
    Plan(Box<LoadPlan>),
    /// A dry run naming no table: every table found would be accepted.
    TablesChecked(LoadTablesChecked),
    /// The request named a table: that table's load, accepted.
    Accepted(LoadAccepted),
    /// A dry run naming a table: the load would be accepted.
    Checked(LoadChecked),
    /// An answer this version does not know, as the service sent it.
    Other(Value),
}

impl LoadSubmitted {
    /// Read the answer to a load request by the status it came with: a
    /// dry run is answered 200 and a load that was started 202, and within
    /// each the request that named no table carries `tables` or `plan`. An
    /// answer that fits none of the shapes its status allows is kept whole
    /// as [`Other`](Self::Other).
    fn from_answer(status: u16, answer: Value) -> Self {
        let read = match status {
            STATUS_OK if answer.get("tables").is_some() => {
                LoadTablesChecked::deserialize(&answer).map(Self::TablesChecked)
            }
            STATUS_OK => LoadChecked::deserialize(&answer).map(Self::Checked),
            STATUS_ACCEPTED if answer.get("plan").is_some() => {
                LoadPlan::deserialize(&answer).map(|plan| Self::Plan(Box::new(plan)))
            }
            STATUS_ACCEPTED => LoadAccepted::deserialize(&answer).map(Self::Accepted),
            _ => return Self::Other(answer),
        };
        read.unwrap_or(Self::Other(answer))
    }
}

/// The key of `extra` that names a field `T` already has, if any. Such a
/// key would be written after the field and silently replace it. Found by
/// reading the key back: a key the type names is read into its field (or
/// fails to read), so it never comes back in the type's own `extra`.
#[cfg(feature = "remote")]
fn shadowing_key<'a, T: DeserializeOwned>(
    minimal: &Value,
    extra: &'a Map<String, Value>,
    extra_of: fn(&T) -> &Map<String, Value>,
) -> Option<&'a str> {
    extra.keys().map(String::as_str).find(|key| {
        let mut probe = minimal.clone();
        probe[*key] = Value::Null;
        !serde_json::from_value::<T>(probe).is_ok_and(|read| extra_of(&read).contains_key(*key))
    })
}

#[cfg(feature = "remote")]
impl LoadRequest {
    /// Refuse a request whose `extra`, here or on its source, names a field
    /// the type already has: the two would be written under one key and the
    /// service would see only the one from `extra`.
    pub(crate) fn check_extra(&self) -> Result<(), InfinoError> {
        let source = json!({ "kind": "" });
        let request = json!({ "source": source });
        let key = shadowing_key::<LoadRequest>(&request, &self.extra, |r| &r.extra)
            .or_else(|| shadowing_key::<LoadSource>(&source, &self.source.extra, |s| &s.extra));
        match key {
            Some(key) => Err(InfinoError::Config(format!(
                "load: `{key}` in `extra` names a field of the request; set that field instead"
            ))),
            None => Ok(()),
        }
    }
}

/// A load of one table, or a cancel of one, accepted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadAccepted {
    /// The load's name.
    pub job: String,
    /// Where the load stands.
    pub state: LoadState,
}

/// The answer to a dry run naming a table: the load would be accepted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadChecked {
    /// The name the load would have.
    pub job: String,
    /// Always `true`: a load that would be refused is answered with an
    /// error.
    pub admissible: bool,
}

/// The answer to a dry run naming no table: every table found would be
/// accepted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadTablesChecked {
    /// The tables that would be loaded, one per folder found.
    pub tables: Vec<LoadFolderTable>,
    /// Always `true`: a request that would be refused is answered with an
    /// error.
    pub admissible: bool,
    /// Files left out because they hold the same rows as files that are
    /// read.
    #[serde(default, deserialize_with = "null_default")]
    pub copies_left_out: u64,
    /// Data files directly under the source which no table reads.
    #[serde(default, deserialize_with = "null_default")]
    pub files_left_out: u64,
}

/// One table a request naming no table loads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadFolderTable {
    /// The folder the table is read from, relative to the source.
    pub folder: String,
    /// The name the table was given.
    pub table: String,
    /// The name of the table's own load.
    pub job: String,
    /// The file-name patterns the table's files are read by.
    #[serde(default, deserialize_with = "null_default")]
    pub key_patterns: Vec<String>,
}

/// A request naming no table, as its plan stands.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadPlan {
    /// The plan's id, which [`Connection::load_plan_status`] follows it by.
    pub plan: String,
    /// Where the plan stands: `admitting`, `admitted`, `failed` or
    /// `unknown`.
    pub state: String,
    /// The request as it was sent.
    pub request: LoadRequest,
    /// When the request was accepted, in milliseconds since the Unix epoch.
    pub started_ms: u64,
    /// When the plan last changed, in milliseconds since the Unix epoch.
    pub updated_ms: u64,
    /// The tables found, each with its own load, once the plan is admitted.
    #[serde(default, deserialize_with = "null_default")]
    pub tables: Vec<LoadFolderTable>,
    /// Why the plan failed, when it did.
    pub error: Option<String>,
    /// Files left out because they hold the same rows as files that are
    /// read.
    #[serde(default, deserialize_with = "null_default")]
    pub copies_left_out: u64,
    /// Data files directly under the source which no table reads.
    #[serde(default, deserialize_with = "null_default")]
    pub files_left_out: u64,
}

/// The status of one table's load.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadStatus {
    /// The load's name.
    pub job: String,
    /// Where the load stands.
    pub state: LoadState,
    /// The request the load was started with.
    pub request: LoadRequest,
    /// When the load was accepted, in milliseconds since the Unix epoch.
    pub started_ms: u64,
    /// When the status last changed, in milliseconds since the Unix epoch.
    pub updated_ms: u64,
    /// Why the load failed or stopped, or what it is waiting for.
    pub error: Option<String>,
    /// How far the load has got.
    pub progress: Option<LoadProgress>,
    /// What the load has been billed so far.
    pub usage: Option<LoadUsage>,
    /// The column names and roles the load settled on.
    pub schema: Option<LoadSchema>,
    /// The embedding capacity the load runs on, while it waits for it.
    pub host: Option<LoadHost>,
    /// A waiting load's place in the shared queue.
    pub queue: Option<LoadQueuePosition>,
    /// Each part's share, when the load runs in several parts.
    #[serde(default, deserialize_with = "null_default")]
    pub parts: Vec<LoadPart>,
    /// How a table loaded with `sync` is being kept matching its source.
    pub sync: Option<LoadSyncStatus>,
    /// Why the service stopped a load it will start again by itself.
    pub stopped_for: Option<String>,
    /// When the service starts a stopped load again.
    pub offered_again_ms: Option<u64>,
    /// When the table the load filled was ready to be queried.
    pub ready_ms: Option<u64>,
    /// How many files under the source no row came from.
    #[serde(default, deserialize_with = "null_default")]
    pub unmatched_paths: u64,
}

/// How far a load has got. The counts are cumulative since it began.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct LoadProgress {
    /// The index of the source file the load has reached.
    #[serde(deserialize_with = "null_default")]
    pub shard: u64,
    /// The index of the row group it has reached within that file.
    #[serde(deserialize_with = "null_default")]
    pub row_group: u64,
    /// Rows committed to the table so far.
    #[serde(deserialize_with = "null_default")]
    pub rows_committed: u64,
    /// Commits made so far.
    #[serde(deserialize_with = "null_default")]
    pub commits: u64,
    /// Table optimizations run so far.
    #[serde(deserialize_with = "null_default")]
    pub optimizes: u64,
    /// Texts embedded so far.
    #[serde(deserialize_with = "null_default")]
    pub embedded_texts: u64,
    /// Texts embedded and not yet committed.
    #[serde(deserialize_with = "null_default")]
    pub embedding_in_flight: u64,
    /// Source bytes read so far.
    #[serde(deserialize_with = "null_default")]
    pub bytes_read: u64,
    /// Every row the source holds, when that is known up front.
    pub rows_total: Option<u64>,
    /// The highest number a synced load has given a source file.
    pub last_file_no: Option<u32>,
    /// How many source files were deferred to the next sync pass.
    #[serde(deserialize_with = "null_default")]
    pub deferred_count: u64,
    /// The first of the deferred source files, by key.
    #[serde(deserialize_with = "null_default")]
    pub deferred_files: Vec<String>,
    /// How many source files could not be read whole at one version.
    #[serde(deserialize_with = "null_default")]
    pub incomplete_count: u64,
    /// The first of the incomplete source files, by key.
    #[serde(deserialize_with = "null_default")]
    pub incomplete_files: Vec<String>,
}

/// One part of a load that runs in several parts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadPart {
    /// The part's number, from 0.
    pub index: u32,
    /// Where the part stands.
    pub state: LoadState,
    /// The address of the machine running the part, once one took it.
    pub agent: Option<String>,
    /// Why the part failed or stopped, or what it is waiting for.
    pub error: Option<String>,
    /// How far the part has got.
    pub progress: Option<LoadProgress>,
    /// Why the service stopped a part it will start again by itself.
    pub stopped_for: Option<String>,
    /// When the service starts a stopped part again.
    pub offered_again_ms: Option<u64>,
}

/// A waiting load's place in the shared queue.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadQueuePosition {
    /// The load's place in the queue; 1 is the next to run.
    pub position: u32,
    /// How many loads are waiting in the queue.
    pub of: u32,
}

/// The state of the embedding capacity a load runs on.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadHost {
    /// The capacity's state, when the service reports one.
    pub state: Option<String>,
    /// The error the capacity last reported.
    pub error: Option<String>,
    /// How many seconds to wait before asking for the status again.
    pub retry_after_secs: Option<u64>,
}

/// The column names and roles a load settled on.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct LoadSchema {
    /// Source column name to table column name, for renamed columns.
    #[serde(deserialize_with = "null_default")]
    pub name_map: BTreeMap<String, String>,
    /// The full-text indexes the table has.
    #[serde(deserialize_with = "null_default")]
    pub fts: Vec<LoadFts>,
    /// The table's embedding column.
    pub embed: Option<LoadEmbed>,
}

/// How a table loaded with `sync` is being kept matching its source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadSyncStatus {
    /// Files of the latest pass that were new.
    pub new: u64,
    /// Files of the latest pass that were rewritten.
    pub rewritten: u64,
    /// Files of the latest pass that were gone.
    pub gone: u64,
    /// Whether a pass is running now.
    pub in_progress: bool,
    /// When the last pass ended.
    pub last_pass_ms: Option<u64>,
    /// When the next pass is due.
    pub next_due_ms: Option<u64>,
    /// When the source folder listed least recently was last listed.
    pub oldest_listing_ms: Option<u64>,
    /// When the table was last found matching its source.
    pub synced_ms: Option<u64>,
    /// The first folders whose listing failed on the latest pass.
    #[serde(default, deserialize_with = "null_default")]
    pub unlisted: Vec<String>,
    /// How many folders' listings failed on the latest pass.
    #[serde(default, deserialize_with = "null_default")]
    pub unlisted_count: u64,
}

/// What a load has been billed so far.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct LoadUsage {
    /// Rows committed and billed.
    pub rows: u64,
    /// Vectors committed and billed.
    pub vectors: u64,
    /// The text and vector bytes written.
    pub logical_bytes: u64,
    /// The write usage billed, in thousandths of a write token.
    pub write_millitokens: u64,
}

/// The files a sync pass applies, as [`Connection::sync`] returns them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SyncAnswer {
    /// The name of the table's load, which the pass runs as part of.
    pub job: String,
    /// Where the table's load stands now.
    pub state: LoadState,
    /// Files the source holds that the table has not loaded.
    pub new: Vec<SyncFile>,
    /// Files the table loaded that the source now holds at another version.
    pub rewritten: Vec<SyncFile>,
    /// Files the table loaded that the source no longer holds.
    pub gone: Vec<SyncFile>,
    /// Files that changed past the ones this pass applies.
    #[serde(default, deserialize_with = "null_default")]
    pub deferred: u64,
    /// `true` on the answer to a dry run.
    #[serde(default, deserialize_with = "null_default")]
    pub dry_run: bool,
    /// The first folders of the source that could not be listed.
    #[serde(default, deserialize_with = "null_default")]
    pub unlisted: Vec<String>,
}

/// One source file a sync pass applies.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SyncFile {
    /// The file's key, relative to the source the table was loaded from.
    pub key: String,
    /// The number the file's rows carry in the table.
    pub file_no: u32,
    /// What became of the file: `new`, `rewritten` or `gone`.
    pub change: String,
    /// The version the file was listed at.
    pub marker: Option<String>,
    /// The file's ETag as listed, when the store reports one.
    pub etag: Option<String>,
    /// The file's size in bytes, as listed.
    #[serde(default, deserialize_with = "null_default")]
    pub size: u64,
    /// When the file was last modified, in milliseconds since the Unix
    /// epoch.
    #[serde(default, deserialize_with = "null_default")]
    pub mtime_ms: u64,
    /// The rows the file yielded when the table last loaded it.
    #[serde(default, deserialize_with = "null_default")]
    pub rows: u64,
    /// Which part of a pass run in several parts applies it.
    #[serde(default, deserialize_with = "null_default")]
    pub part: u32,
}

// ---------------------------------------------------------------------------
// Connection methods
// ---------------------------------------------------------------------------

impl Connection {
    /// Find every line of a full-text-indexed column that holds `literal`,
    /// with the columns that place it. **Experimental:** the signature may
    /// change.
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. The account needs the agent APIs
    /// enabled: until then the service answers 403, which surfaces as
    /// [`InfinoError::Backend`] with `server returned 403` in the message.
    ///
    /// ```no_run
    /// use infino::hosted::FindOptions;
    ///
    /// let db = infino::connect("https://api.example.com/mydb")?;
    /// let options = FindOptions::new()
    ///     .with_projection(["path", "start_line"])
    ///     .with_group_by("path")
    ///     .with_limit(20);
    /// let found = db.find("code", "content", "retry_budget", &options)?;
    /// for line in &found.lines {
    ///     println!("{:?}: {}", line.columns.get("path"), line.line);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn find(
        &self,
        table: &str,
        field: &str,
        literal: &str,
        options: &FindOptions,
    ) -> Result<FindResult, InfinoError> {
        typed("find", self.find_raw(table, field, literal, options)?)
    }

    /// Ask whether `rows`, which `statement` returned, answer `question`:
    /// the verdict the service's sub-agent holds its own queries to.
    /// **Experimental:** the signature may change.
    ///
    /// `field` is the full-text-indexed column the statement searched. Sent
    /// with no rows, the answer says which of the question's terms the data
    /// holds, before any query is spent.
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. The account needs the agent APIs
    /// enabled: until then the service answers 403, which surfaces as
    /// [`InfinoError::Backend`] with `server returned 403` in the message.
    ///
    /// ```no_run
    /// use infino::serde_json::json;
    ///
    /// let db = infino::connect("https://api.example.com/mydb")?;
    /// let verdict = db.validate(
    ///     "code",
    ///     "content",
    ///     "SELECT path FROM code WHERE content ILIKE '%write_pointer%'",
    ///     &[json!({"path": "README.md"})],
    ///     Some("Where is `write_pointer` called?"),
    /// )?;
    /// if !verdict.valid {
    ///     println!("refused: {:?}", verdict.reason);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn validate(
        &self,
        table: &str,
        field: &str,
        statement: &str,
        rows: &[Value],
        question: Option<&str>,
    ) -> Result<Validation, InfinoError> {
        typed(
            "validate",
            self.validate_raw(table, field, statement, rows, question)?,
        )
    }

    /// Every join among `tables` (two to eight), each as a predicate ready
    /// to paste into `ON`, measured on the data. **Experimental:** the
    /// signature may change.
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. The account needs the agent APIs
    /// enabled: until then the service answers 403, which surfaces as
    /// [`InfinoError::Backend`] with `server returned 403` in the message.
    /// A table with no card yet is [`InfinoError::NotFound`].
    ///
    /// ```no_run
    /// let db = infino::connect("https://api.example.com/mydb")?;
    /// for join in db.join_keys(&["logs", "issues"])?.joins {
    ///     println!("ON {}", join.predicate);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn join_keys(&self, tables: &[&str]) -> Result<JoinKeys, InfinoError> {
        typed("join_keys", self.join_keys_raw(tables)?)
    }

    /// Read `table`'s card: its schema with index roles, per-column
    /// statistics and sample rows, as the service last computed them.
    /// **Experimental:** the signature may change.
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. The account needs the agent APIs
    /// enabled: until then the service answers 403, which surfaces as
    /// [`InfinoError::Backend`] with `server returned 403` in the message.
    /// A table with no card yet (it is described shortly after it is
    /// created) is [`InfinoError::NotFound`].
    ///
    /// ```no_run
    /// use infino::hosted::TableCardOptions;
    ///
    /// let db = infino::connect("https://api.example.com/mydb")?;
    /// let record = db.table_card("issues", &TableCardOptions::new().with_tier("enriched"))?;
    /// println!("{} rows", record.card["rows"]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn table_card(
        &self,
        table: &str,
        options: &TableCardOptions,
    ) -> Result<TableCardRecord, InfinoError> {
        typed("table_card", self.table_card_raw(table, options)?)
    }

    /// Render the cards of several `tables` as one text, ready to place in a
    /// prompt, ranked for a question when one is given. The same route as
    /// [`table_card`](Self::table_card), in its several-tables form.
    /// **Experimental:** the signature may change.
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. The account needs the agent APIs
    /// enabled: until then the service answers 403, which surfaces as
    /// [`InfinoError::Backend`] with `server returned 403` in the message.
    ///
    /// ```no_run
    /// use infino::hosted::PromptCardsOptions;
    ///
    /// let db = infino::connect("https://api.example.com/mydb")?;
    /// let options = PromptCardsOptions::new().with_question("which issues mention a timeout");
    /// let cards = db.prompt_cards(&["issues", "logs"], &options)?;
    /// println!("{}", cards.cards);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn prompt_cards(
        &self,
        tables: &[&str],
        options: &PromptCardsOptions,
    ) -> Result<PromptCards, InfinoError> {
        typed("prompt_cards", self.prompt_cards_raw(tables, options)?)
    }

    /// Hand `question` to the service's retrieval sub-agent: a model writes
    /// queries over the database's tables until one validates, and the rows
    /// of that query come back as facts. **Experimental:** the signature may
    /// change.
    ///
    /// Each call runs a model loop that is billed to the account as
    /// inference; [`SubAgentAnswer::inference_tokens`] is the count it was
    /// billed on. A question whose queries retrieved nothing still succeeds,
    /// with no facts and the reason in [`SubAgentAnswer::error`].
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. The account needs the agent APIs
    /// enabled: until then the service answers 403, which surfaces as
    /// [`InfinoError::Backend`] with `server returned 403` in the message.
    ///
    /// ```no_run
    /// use infino::hosted::SubAgentOptions;
    ///
    /// let db = infino::connect("https://api.example.com/mydb")?;
    /// let options = SubAgentOptions::new().with_table("logs").with_k(5);
    /// let answer = db.sub_agent("Which services logged a timeout last week?", &options)?;
    /// for fact in &answer.facts {
    ///     println!("{:?}", fact.row);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sub_agent(
        &self,
        question: &str,
        options: &SubAgentOptions,
    ) -> Result<SubAgentAnswer, InfinoError> {
        typed("sub_agent", self.sub_agent_raw(question, options)?)
    }

    /// Expand `rows`, which a search or a statement over `table` returned,
    /// to the rows of every other table they point at, with the facts the
    /// graph holds for them. **Experimental:** the signature may change.
    ///
    /// `query` is the words a search ranked by and `statement` the SQL that
    /// returned the rows, when there was one. Results come back only where
    /// the service has a graph for the database; where it has none the
    /// answer is empty and its `note` says why.
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. The account needs the agent APIs
    /// enabled: until then the service answers 403, which surfaces as
    /// [`InfinoError::Backend`] with `server returned 403` in the message.
    ///
    /// ```no_run
    /// use infino::serde_json::json;
    ///
    /// let db = infino::connect("https://api.example.com/mydb")?;
    /// let rows = [json!({"_id": "1048", "title": "Checkout fails when the cart is empty"})];
    /// let expansion = db.graph_expand("issues", &rows, Some("checkout empty cart"), None)?;
    /// for reached in &expansion.connected {
    ///     println!("{}: {} rows", reached.table, reached.rows.len());
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn graph_expand(
        &self,
        table: &str,
        rows: &[Value],
        query: Option<&str>,
        statement: Option<&str>,
    ) -> Result<GraphExpansion, InfinoError> {
        typed(
            "graph_expand",
            self.graph_expand_raw(table, rows, query, statement)?,
        )
    }

    /// Run one SQL statement over `facts`, the facts the service's knowledge
    /// graph read from the database's text. **Experimental:** the signature
    /// may change.
    ///
    /// Rows come back only where the service has a graph for the database;
    /// where it has none the answer is empty and its `note` says why.
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. The account needs the agent APIs
    /// enabled: until then the service answers 403, which surfaces as
    /// [`InfinoError::Backend`] with `server returned 403` in the message.
    ///
    /// ```no_run
    /// let db = infino::connect("https://api.example.com/mydb")?;
    /// let facts = db.graph_facts(
    ///     "SELECT subject, relation, object FROM facts WHERE subject = 'Acme Corp' LIMIT 20",
    /// )?;
    /// println!("{} facts", facts.rows.len());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn graph_facts(&self, sql: &str) -> Result<GraphFacts, InfinoError> {
        typed("graph_facts", self.graph_facts_raw(sql)?)
    }

    /// Start a load: the service reads the files at the request's source,
    /// derives a searchable schema, embeds the text and writes the rows into
    /// a table. **Experimental:** the signature may change.
    ///
    /// The call returns once the load is accepted; the load then runs on its
    /// own and is followed with [`load_status`](Self::load_status). This is
    /// not [`Supertable::hydrate`](crate::Supertable::hydrate), which bulk
    /// loads batches the caller holds into a local table.
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. A table that already has a load
    /// on record is [`InfinoError::AlreadyExists`], and a record that
    /// changed while the request was applied is [`InfinoError::Conflict`]
    /// (send the request again).
    ///
    /// ```no_run
    /// use infino::hosted::{LoadFormat, LoadRequest, LoadSource, LoadSubmitted};
    ///
    /// let db = infino::connect("https://api.example.com/analytics")?;
    /// let request = LoadRequest::new(LoadSource::bucket("example-exports", "tickets/2026/"))
    ///     .with_table("support_tickets")
    ///     .with_format(LoadFormat::NDJSON);
    /// if let LoadSubmitted::Accepted(load) = db.load(&request)? {
    ///     println!("{} is {}", load.job, load.state.as_str());
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn load(&self, request: &LoadRequest) -> Result<LoadSubmitted, InfinoError> {
        let (status, answer) = self.load_answer(request)?;
        Ok(LoadSubmitted::from_answer(status, answer))
    }

    /// Where `table`'s load stands: its state, the request it was started
    /// with, its progress and the usage billed so far. Poll it; a load that
    /// has ended keeps answering until [`cancel_load`](Self::cancel_load)
    /// clears it. **Experimental:** the signature may change.
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. A table with no load on record
    /// is [`InfinoError::NotFound`].
    ///
    /// ```no_run
    /// use infino::hosted::LoadState;
    ///
    /// let db = infino::connect("https://api.example.com/analytics")?;
    /// let status = db.load_status("support_tickets")?;
    /// if status.state == LoadState::FAILED {
    ///     println!("failed: {:?}", status.error);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn load_status(&self, table: &str) -> Result<LoadStatus, InfinoError> {
        typed("load_status", self.load_status_raw(table)?)
    }

    /// Where the plan of a load that named no table stands, and its tables
    /// once they are found. `plan` is the id [`load`](Self::load) answered
    /// with. The same route as [`load_status`](Self::load_status), followed
    /// by plan. **Experimental:** the signature may change.
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. An unknown plan is
    /// [`InfinoError::NotFound`].
    ///
    /// ```no_run
    /// let db = infino::connect("https://api.example.com/analytics")?;
    /// let plan = db.load_plan_status("plan-id")?;
    /// for table in &plan.tables {
    ///     println!("{} loads from {}", table.table, table.folder);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn load_plan_status(&self, plan: &str) -> Result<LoadPlan, InfinoError> {
        typed("load_plan_status", self.load_plan_status_raw(plan)?)
    }

    /// Cancel `table`'s load when it is still running, or clear its record
    /// when it has ended so the table can be loaded again.
    /// **Experimental:** the signature may change.
    ///
    /// Returns the load being cancelled, or `None` when a load that had
    /// ended was cleared. Clearing does not touch the table or its rows.
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. A table with no load on record
    /// is [`InfinoError::NotFound`].
    ///
    /// ```no_run
    /// let db = infino::connect("https://api.example.com/analytics")?;
    /// match db.cancel_load("support_tickets")? {
    ///     Some(load) => println!("{} is {}", load.job, load.state.as_str()),
    ///     None => println!("cleared"),
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn cancel_load(&self, table: &str) -> Result<Option<LoadAccepted>, InfinoError> {
        self.cancel_load_raw(table)?
            .map(|answer| typed("cancel_load", answer))
            .transpose()
    }

    /// Bring `table`, which was loaded with `sync`, back in line with its
    /// source now, without waiting for the next scheduled pass. With
    /// `dry_run`, report the files that changed and apply nothing.
    /// **Experimental:** the signature may change.
    ///
    /// Available on an Infino Cloud connection only; a local connection
    /// returns [`InfinoError::Unsupported`]. A table with no load on record
    /// is [`InfinoError::NotFound`]; one that was not loaded with `sync`, or
    /// whose load or another pass is still running, is
    /// [`InfinoError::Conflict`]. A table name that is empty, is `.` or
    /// `..`, or holds `/`, `\`, `?`, `#`, `%`, whitespace or a control
    /// character is [`InfinoError::Config`], before any request is sent.
    ///
    /// ```no_run
    /// let db = infino::connect("https://api.example.com/analytics")?;
    /// let pass = db.sync("support_tickets", true)?;
    /// println!("{} new, {} rewritten, {} gone", pass.new.len(), pass.rewritten.len(), pass.gone.len());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn sync(&self, table: &str, dry_run: bool) -> Result<SyncAnswer, InfinoError> {
        typed("sync", self.sync_raw(table, dry_run)?)
    }
}

/// Read an answer into the type its operation returns. A field the type
/// does not name is ignored, so an answer that gained one still reads.
fn typed<T: DeserializeOwned>(op: &str, answer: Value) -> Result<T, InfinoError> {
    serde_json::from_value(answer)
        .map_err(|e| InfinoError::Backend(format!("{op}: parsing response: {e}")))
}

/// The preview operations with their answers as the service sent them: the
/// parsed JSON body, with every field it carried and none added.
///
/// These are the one request path per route. The typed methods above read
/// their types from what these return, and the language bindings hand it on
/// unchanged, so a field the service adds reaches a binding's caller
/// without a new release. They are public only so the bindings, which are
/// separate crates, can reach them; they are hidden from the documentation
/// and are not part of the stable API. Rust callers use the typed methods.
impl Connection {
    /// [`find`](Self::find), with the answer as the service sent it.
    #[doc(hidden)]
    pub fn find_raw(
        &self,
        table: &str,
        field: &str,
        literal: &str,
        options: &FindOptions,
    ) -> Result<Value, InfinoError> {
        on_cloud!(self, "find", c => c.find(table, field, literal, options);
            table, field, literal, options)
    }

    /// [`validate`](Self::validate), with the answer as the service sent it.
    #[doc(hidden)]
    pub fn validate_raw(
        &self,
        table: &str,
        field: &str,
        statement: &str,
        rows: &[Value],
        question: Option<&str>,
    ) -> Result<Value, InfinoError> {
        on_cloud!(self, "validate", c => c.validate(table, field, statement, rows, question);
            table, field, statement, rows, question)
    }

    /// [`join_keys`](Self::join_keys), with the answer as the service sent
    /// it.
    #[doc(hidden)]
    pub fn join_keys_raw(&self, tables: &[&str]) -> Result<Value, InfinoError> {
        on_cloud!(self, "join_keys", c => c.join_keys(tables); tables)
    }

    /// [`table_card`](Self::table_card), with the answer as the service sent
    /// it.
    #[doc(hidden)]
    pub fn table_card_raw(
        &self,
        table: &str,
        options: &TableCardOptions,
    ) -> Result<Value, InfinoError> {
        on_cloud!(self, "table_card", c => c.table_card(table, options); table, options)
    }

    /// [`prompt_cards`](Self::prompt_cards), with the answer as the service
    /// sent it.
    #[doc(hidden)]
    pub fn prompt_cards_raw(
        &self,
        tables: &[&str],
        options: &PromptCardsOptions,
    ) -> Result<Value, InfinoError> {
        on_cloud!(self, "prompt_cards", c => c.prompt_cards(tables, options); tables, options)
    }

    /// [`sub_agent`](Self::sub_agent), with the answer as the service sent
    /// it.
    #[doc(hidden)]
    pub fn sub_agent_raw(
        &self,
        question: &str,
        options: &SubAgentOptions,
    ) -> Result<Value, InfinoError> {
        on_cloud!(self, "sub_agent", c => c.sub_agent(question, options); question, options)
    }

    /// [`graph_expand`](Self::graph_expand), with the answer as the service
    /// sent it.
    #[doc(hidden)]
    pub fn graph_expand_raw(
        &self,
        table: &str,
        rows: &[Value],
        query: Option<&str>,
        statement: Option<&str>,
    ) -> Result<Value, InfinoError> {
        on_cloud!(self, "graph_expand", c => c.graph_expand(table, rows, query, statement);
            table, rows, query, statement)
    }

    /// [`graph_facts`](Self::graph_facts), with the answer as the service
    /// sent it.
    #[doc(hidden)]
    pub fn graph_facts_raw(&self, sql: &str) -> Result<Value, InfinoError> {
        on_cloud!(self, "graph_facts", c => c.graph_facts(sql); sql)
    }

    /// [`load`](Self::load), with the answer as the service sent it.
    #[doc(hidden)]
    pub fn load_raw(&self, request: &LoadRequest) -> Result<Value, InfinoError> {
        self.load_answer(request).map(|(_, answer)| answer)
    }

    /// The answer to a load request with the status it came with, which is
    /// what tells a dry run's answer from a started load's.
    fn load_answer(&self, request: &LoadRequest) -> Result<(u16, Value), InfinoError> {
        on_cloud!(self, "load", c => c.load(request); request)
    }

    /// [`load_status`](Self::load_status), with the answer as the service
    /// sent it.
    #[doc(hidden)]
    pub fn load_status_raw(&self, table: &str) -> Result<Value, InfinoError> {
        on_cloud!(self, "load_status", c => c.load_status(table); table)
    }

    /// [`load_plan_status`](Self::load_plan_status), with the answer as the
    /// service sent it.
    #[doc(hidden)]
    pub fn load_plan_status_raw(&self, plan: &str) -> Result<Value, InfinoError> {
        on_cloud!(self, "load_plan_status", c => c.load_plan_status(plan); plan)
    }

    /// [`cancel_load`](Self::cancel_load), with the answer as the service
    /// sent it; `None` when it answered with no body.
    #[doc(hidden)]
    pub fn cancel_load_raw(&self, table: &str) -> Result<Option<Value>, InfinoError> {
        on_cloud!(self, "cancel_load", c => c.cancel_load(table); table)
    }

    /// [`sync`](Self::sync), with the answer as the service sent it.
    #[doc(hidden)]
    pub fn sync_raw(&self, table: &str, dry_run: bool) -> Result<Value, InfinoError> {
        on_cloud!(self, "sync", c => c.sync(table, dry_run); table, dry_run)
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Debug;

    use serde_json::json;

    use super::*;
    use crate::connect;

    /// The refusal names the operation and Infino Cloud.
    fn assert_cloud_only<T: Debug>(op: &str, result: Result<T, InfinoError>) {
        match result {
            Err(InfinoError::Unsupported(message)) => {
                assert!(message.contains(op), "{message}");
                assert!(
                    message.contains("needs an Infino Cloud connection"),
                    "{message}"
                );
            }
            other => panic!("{op}: expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn every_preview_operation_is_refused_on_a_local_connection() {
        let db = connect("memory://").expect("connect");
        let rows = [json!({"id": 1})];
        assert_cloud_only("find", db.find("t", "body", "x", &FindOptions::new()));
        assert_cloud_only(
            "validate",
            db.validate("t", "body", "SELECT 1", &rows, None),
        );
        assert_cloud_only("join_keys", db.join_keys(&["a", "b"]));
        assert_cloud_only("table_card", db.table_card("t", &TableCardOptions::new()));
        assert_cloud_only(
            "prompt_cards",
            db.prompt_cards(&["a", "b"], &PromptCardsOptions::new()),
        );
        assert_cloud_only("sub_agent", db.sub_agent("why?", &SubAgentOptions::new()));
        assert_cloud_only("graph_expand", db.graph_expand("t", &rows, None, None));
        assert_cloud_only("graph_facts", db.graph_facts("SELECT 1 FROM facts"));
        assert_cloud_only(
            "load",
            db.load(&LoadRequest::new(LoadSource::prefix("staged/"))),
        );
        assert_cloud_only("load_status", db.load_status("t"));
        assert_cloud_only("load_plan_status", db.load_plan_status("p"));
        assert_cloud_only("cancel_load", db.cancel_load("t"));
        assert_cloud_only("sync", db.sync("t", false));
    }

    /// A format this version does not name is sent as given and reads back
    /// from a status unchanged.
    #[test]
    fn an_unknown_load_format_round_trips() {
        let request =
            LoadRequest::new(LoadSource::prefix("staged/")).with_format(LoadFormat::new("avro"));
        let wire = serde_json::to_value(&request).expect("serialize");
        assert_eq!(
            wire,
            json!({"source": {"kind": "prefix", "prefix": "staged/"}, "format": "avro"})
        );
        let back: LoadRequest = serde_json::from_value(wire).expect("deserialize");
        assert_eq!(back.format.as_ref().map(LoadFormat::as_str), Some("avro"));
        assert_eq!(back, request);
        assert_eq!(LoadFormat::from("ndjson"), LoadFormat::NDJSON);
    }

    /// A request field or a source form this version does not name is kept,
    /// so it is sent on and the service decides.
    #[test]
    fn unknown_request_fields_are_kept() {
        let wire = json!({
            "source": {"kind": "elsewhere", "locator": "x"},
            "later_option": 7,
        });
        let request: LoadRequest = serde_json::from_value(wire.clone()).expect("deserialize");
        assert_eq!(request.extra.get("later_option"), Some(&json!(7)));
        assert_eq!(request.source.extra.get("locator"), Some(&json!("x")));
        assert_eq!(serde_json::to_value(&request).expect("serialize"), wire);
    }

    /// An option left unset is left out of the body: the service refuses a
    /// null where it expects a value.
    #[test]
    fn unset_options_are_left_out_of_the_body() {
        assert_eq!(
            serde_json::to_value(FindOptions::new()).expect("serialize"),
            json!({})
        );
        assert_eq!(
            serde_json::to_value(SubAgentOptions::new().with_k(3_u32)).expect("serialize"),
            json!({"k": 3})
        );
    }
}
