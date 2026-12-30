// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Idempotency tokens: what lets a writer retry a commit, or resume after a
//! crash, without applying it twice.
//!
//! A caller passes an [`IdempotencyToken`] with a write. The commit records
//! the token in the manifest list it publishes, in the same object as the
//! rows, so the pointer swap that makes the rows visible also makes the
//! token visible. A later commit carrying a token the list already holds
//! succeeds without publishing anything.
//!
//! Three forms:
//!  - a **key** is an opaque string, one entry per write. It suits
//!    independent requests, such as an HTTP client retrying an append.
//!  - a **sequence** is a scope and a number that rises with each commit
//!    under that scope, one entry per scope however many commits it makes.
//!    It suits a single writer that commits many times, such as a loader or
//!    a streaming sink, and lets a resumed writer ask how far it got. The
//!    engine requires only that the number rises within a scope; the writer
//!    must not commit two numbers of one scope at once.
//!  - a **fence** is a sequence whose writer can be replaced. It carries two
//!    numbers: an `epoch`, which names the writer, and a `seq`, which counts
//!    that writer's commits. A writer taking the scope over uses a higher
//!    epoch, and its first commit (which may carry no rows) records it. From
//!    then on a write of a lower epoch is refused, whatever its `seq`: its
//!    writer has been replaced. Within one epoch the `seq` works as a
//!    sequence's number does, so a retry is skipped. Only the write that
//!    carries the token is checked: a write passed without one is not.
//!    The scope's entry holds the pair as one number, `epoch << 32 | seq`.
//!    Fence scopes are kept apart from sequence scopes, so a sequence and
//!    a fence of the same scope name never read each other's number.
//!
//! A token names one exact write: each entry records how many rows its write
//! carried, and a write reusing a held token with a different row count is
//! refused rather than skipped, since skipping it would drop the rows the
//! first write did not carry.
//!
//! Entries expire after the table's token retention, which the list
//! records: the `idempotency_token_ttl` of the latest commit that recorded a
//! token, so every handle, whatever its own setting, expires by the same
//! retention. Key entries are also capped at [`MAX_KEY_ENTRIES`], so under
//! heavy keyed traffic the cap, not the retention, bounds how long a key is
//! kept; a writer that commits often holds one sequence entry instead. The
//! list remembers the newest expiry it applied, so [`TokenStatus::Expired`]
//! tells "may have committed, no longer known" apart from
//! [`TokenStatus::Absent`].
//!
//! One exception: a fence entry holding an epoch above zero never expires.
//! It is what refuses the writers of every earlier epoch, and once expired
//! it would read as absent, so a replaced writer would commit again. An
//! entry at epoch zero refuses no writer, so it expires as a sequence's
//! does.

use std::{
    collections::BTreeMap,
    fmt,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};

/// Most key entries a list keeps. Past it the oldest are dropped first, as
/// if they had expired. Sequence entries are not capped: there is one per
/// writer.
pub(crate) const MAX_KEY_ENTRIES: usize = 10_000;

/// Where a fence's epoch sits in the one number its scope's entry holds:
/// the bits above its `seq`.
const FENCE_EPOCH_SHIFT: u32 = u32::BITS;

/// The one number a scope's entry holds for fence `(epoch, seq)`: a later
/// epoch is always the larger number, whatever the `seq`s.
fn fence_number(epoch: u32, seq: u32) -> u64 {
    (u64::from(epoch) << FENCE_EPOCH_SHIFT) | u64::from(seq)
}

/// The epoch of a scope's number, as [`fence_number`] wrote it.
fn epoch_of(number: u64) -> u64 {
    number >> FENCE_EPOCH_SHIFT
}

/// Identifies a write so that applying it twice commits it once.
///
/// Passed as the trailing argument of the write calls; `None` there commits
/// as a write without a token always has, and records nothing.
///
/// New forms may be added, so a `match` on it needs a wildcard arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IdempotencyToken<'a> {
    /// One write, named by an opaque string the caller chooses.
    Key(&'a str),
    /// The `seq`th commit of the writer named `scope`. A commit is skipped
    /// when the table already holds `seq` or a later one for `scope`.
    Sequence {
        /// The writer.
        scope: &'a str,
        /// Rises with each commit the writer makes; need not be contiguous.
        seq: u64,
    },
    /// The `seq`th commit of writer `epoch` under `scope`, where a writer
    /// of a higher epoch may take `scope` over. A commit is refused with
    /// `InfinoError::Fenced` when the table holds a higher epoch for
    /// `scope`: the writer passing it has been replaced. Within one epoch
    /// `seq` works as a [`Self::Sequence`]'s number: a commit is skipped
    /// when the table holds it or a later one. A writer takes `scope` over
    /// by committing its epoch, with no rows if it has none yet (see
    /// `Supertable::commit_staged`).
    ///
    /// The table holds the pair as the one number `epoch << 32 | seq`, which
    /// [`TokenStatus`] reports. Fence scopes are apart from
    /// [`Self::Sequence`] scopes: the two never share an entry.
    Fence {
        /// The scope the writers take over from one another.
        scope: &'a str,
        /// The writer: each writer taking `scope` over uses a higher epoch
        /// than every writer before it.
        epoch: u32,
        /// Rises with each commit of the writer; need not be contiguous.
        seq: u32,
    },
}

impl<'a> From<&'a str> for IdempotencyToken<'a> {
    fn from(key: &'a str) -> Self {
        IdempotencyToken::Key(key)
    }
}

impl<'a> From<&'a String> for IdempotencyToken<'a> {
    fn from(key: &'a String) -> Self {
        IdempotencyToken::Key(key)
    }
}

impl<'a> IdempotencyToken<'a> {
    /// An owned copy for a write of `rows` rows, carried with its commit
    /// across threads and retries.
    pub(crate) fn to_owned_token(self, rows: u64) -> OwnedToken {
        let kind = match self {
            IdempotencyToken::Key(key) => OwnedKind::Key(key.to_owned()),
            IdempotencyToken::Sequence { scope, seq } => OwnedKind::Sequence {
                scope: scope.to_owned(),
                seq,
            },
            IdempotencyToken::Fence { scope, epoch, seq } => OwnedKind::Fence {
                scope: scope.to_owned(),
                epoch,
                seq,
            },
        };
        OwnedToken {
            kind,
            rows,
            role: TokenRole::Write,
        }
    }

    /// The scope and the number its entry holds for a sequence or a fence;
    /// `None` for a key.
    fn scope_number(self) -> Option<(&'a str, u64)> {
        match self {
            IdempotencyToken::Key(_) => None,
            IdempotencyToken::Sequence { scope, seq } => Some((scope, seq)),
            IdempotencyToken::Fence { scope, epoch, seq } => {
                Some((scope, fence_number(epoch, seq)))
            }
        }
    }

    /// Whether this is a fence, whose scope is kept apart from sequences'.
    fn is_fence(self) -> bool {
        matches!(self, IdempotencyToken::Fence { .. })
    }

    /// The token as a caller reads it in a message.
    fn describe(self) -> String {
        match self {
            IdempotencyToken::Key(key) => format!("{key:?}"),
            IdempotencyToken::Sequence { scope, seq } => format!("{scope:?} seq {seq}"),
            IdempotencyToken::Fence { scope, epoch, seq } => {
                format!("{scope:?} epoch {epoch} seq {seq}")
            }
        }
    }
}

/// Whether a token's write committed, as the table's current list records
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum TokenStatus {
    /// The write committed: the table holds the key, or a number at or past
    /// the sequence's under its scope. For a sequence the fields describe the
    /// scope's latest commit.
    Committed {
        /// The manifest the token was recorded in.
        manifest_id: u64,
        /// When that commit was made, in milliseconds since the Unix epoch.
        committed_ms: u64,
        /// For a sequence or fence token, the scope's latest committed number
        /// (a fence's as `epoch << 32 | seq`): the one asked about or a later
        /// one. `None` for a key.
        seq: Option<u64>,
    },
    /// The table never held the token, or held it before `since_ms`. For a
    /// sequence token whose scope is held at an earlier number, the number
    /// asked about has not committed.
    Absent,
    /// The table does not hold the token, but may have held it after
    /// `since_ms` and dropped it since: retention expired entries that were
    /// at least that recent. Whether the write committed is unknown.
    Expired,
}

/// [`IdempotencyToken`] owned, with the row count of the write it names, as
/// a commit carries it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct OwnedToken {
    kind: OwnedKind,
    /// Rows the write carries.
    pub(crate) rows: u64,
    /// What the commit carrying the token is to the write it names.
    role: TokenRole,
}

/// What a commit carrying an [`OwnedToken`] is to the write the token names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenRole {
    /// The write itself: skipped when the table holds the token.
    Write,
    /// The replacement rows of an update the table accepted under the token
    /// (see [`OwnedToken::for_update_rows`]).
    UpdateRows,
    /// A later commit of an update or delete the table accepted under the
    /// token (see [`OwnedToken::for_mutation_step`]).
    MutationStep,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum OwnedKind {
    Key(String),
    Sequence { scope: String, seq: u64 },
    Fence { scope: String, epoch: u32, seq: u32 },
}

impl OwnedToken {
    /// Whether a list that does not record this token shows the token's
    /// commit was not published. A mutation step never reads as committed
    /// (see [`Idempotency::committed`]), so its absence shows nothing,
    /// though no commit carries one today.
    pub(crate) fn absence_rules_out_publish(&self) -> bool {
        self.role != TokenRole::MutationStep
    }

    pub(crate) fn as_token(&self) -> IdempotencyToken<'_> {
        match &self.kind {
            OwnedKind::Key(key) => IdempotencyToken::Key(key),
            OwnedKind::Sequence { scope, seq } => IdempotencyToken::Sequence { scope, seq: *seq },
            OwnedKind::Fence { scope, epoch, seq } => IdempotencyToken::Fence {
                scope,
                epoch: *epoch,
                seq: *seq,
            },
        }
    }

    /// This token as a later commit of an update or delete the table already
    /// accepted under it carries it.
    ///
    /// Such a commit is never skipped: the mutation was checked against the
    /// token before it wrote anything, and skipping one of its commits would
    /// leave it half applied. It is refused only when a writer of a later
    /// fence epoch has taken the scope over. A later commit of the same
    /// writer does not refuse it, so a writer never cuts off its own
    /// unfinished mutation. It records the token without lowering the
    /// number the scope holds.
    pub(crate) fn for_mutation_step(self) -> Self {
        Self {
            role: TokenRole::MutationStep,
            ..self
        }
    }

    /// This token as the commit of an update's replacement rows carries it,
    /// from the update's first try or from recovery replaying its WAL.
    ///
    /// Nothing of the update is applied before these rows land (an update
    /// under a token lands no tombstone bit before its replacement is
    /// published; see `pipeline::publishes_before_retiring`), so a table
    /// that already holds the token got it from another attempt of the same
    /// update (an earlier WAL a caller's retry superseded, or the retry
    /// itself), or the writer moved its scope past this number and so gave
    /// the update up. Either way these rows must not land: the commit is
    /// refused rather than skipped (see [`Self::refused_when_held`]), and the
    /// update's WAL is dropped with nothing applied. Refused as a fence
    /// too, as any commit under the token is.
    pub(crate) fn for_update_rows(self) -> Self {
        Self {
            role: TokenRole::UpdateRows,
            ..self
        }
    }

    /// Whether a commit carrying this token is refused, rather than skipped,
    /// when another commit recorded the token (see [`Self::for_update_rows`]).
    pub(crate) fn refused_when_held(&self) -> bool {
        self.role == TokenRole::UpdateRows
    }
}

/// Why a token's write is refused rather than committed or skipped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TokenRefused {
    /// A held token passed with a write of another row count.
    Reused(TokenReused),
    /// A fence below the number the table holds for its scope.
    Fenced(Fenced),
}

/// A writer the table's fence has replaced: the table holds a later epoch
/// for the scope than the writer's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Fenced {
    /// The scope.
    pub(crate) scope: String,
    /// The epoch the table holds for it.
    pub(crate) held_epoch: u64,
    /// The writer's epoch.
    pub(crate) epoch: u32,
}

impl fmt::Display for Fenced {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "scope {:?} is at epoch {} on this table, past this writer's {}: another writer took \
             the scope over, so this one's writes are refused",
            self.scope, self.held_epoch, self.epoch
        )
    }
}

/// A held token reused by a write of a different row count: not a retry of
/// the write that recorded it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TokenReused {
    /// The token, as the caller passed it.
    pub(crate) token: String,
    /// Rows the recorded write carried.
    pub(crate) recorded_rows: u64,
    /// Rows the reusing write carries.
    pub(crate) rows: u64,
}

impl fmt::Display for TokenReused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "idempotency token {} committed a write of {} rows, and this write carries {}: a \
             token names one exact write, so retry that write alone and give new rows a new token",
            self.token, self.recorded_rows, self.rows
        )
    }
}

/// A key token's entry. Written in the list as one string,
/// `"<manifest_id> <committed_ms> <rows>"`: a table can hold thousands, and
/// every commit carries them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(into = "String", try_from = "String")]
pub struct TokenEntry {
    /// The manifest the token was recorded in.
    pub manifest_id: u64,
    /// When, in milliseconds since the Unix epoch.
    pub committed_ms: u64,
    /// Rows the write carried.
    pub rows: u64,
}

impl From<TokenEntry> for String {
    fn from(e: TokenEntry) -> Self {
        format!("{} {} {}", e.manifest_id, e.committed_ms, e.rows)
    }
}

impl TryFrom<String> for TokenEntry {
    type Error = String;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        let mut fields = text.split(' ').map(str::parse::<u64>);
        match (fields.next(), fields.next(), fields.next(), fields.next()) {
            (Some(Ok(manifest_id)), Some(Ok(committed_ms)), Some(Ok(rows)), None) => Ok(Self {
                manifest_id,
                committed_ms,
                rows,
            }),
            _ => Err(format!(
                "idempotency key entry {text:?} is not \"<manifest_id> <committed_ms> <rows>\""
            )),
        }
    }
}

/// A sequence scope's entry: its latest committed number.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeqEntry {
    /// The latest number committed under the scope.
    pub seq: u64,
    /// The manifest it was recorded in.
    pub manifest_id: u64,
    /// When, in milliseconds since the Unix epoch.
    pub committed_ms: u64,
    /// Rows the write of `seq` carried.
    pub rows: u64,
}

/// The tokens a manifest list holds. Written in the list, so it lands
/// atomically with the rows of the commit that recorded it, and carried to
/// every list after it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Idempotency {
    /// Key tokens.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub keys: BTreeMap<String, TokenEntry>,
    /// Sequence tokens, by scope.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub sequences: BTreeMap<String, SeqEntry>,
    /// Fence tokens, by scope, each holding `epoch << 32 | seq` as its
    /// number. Apart from [`Self::sequences`], so a sequence's number is
    /// never read as a fence epoch, nor a fence's as a sequence number.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub fences: BTreeMap<String, SeqEntry>,
    /// The newest `committed_ms` among the entries retention dropped. A
    /// token absent from the list may have committed at or before it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expired_through_ms: Option<u64>,
    /// How long entries are kept, in milliseconds; zero keeps them until the
    /// key cap drops them. Set by every commit that records a token, from
    /// its handle's `idempotency_token_ttl`, and applied by every commit.
    /// `None` while no token is held.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ttl_ms: Option<u64>,
    /// An update or delete has been planned on this table under a token.
    /// Set before the first such plan is written, and never cleared: its
    /// WAL carries the token, and an engine that does not know WAL tokens
    /// would replay a plan another attempt of the update superseded,
    /// landing its rows twice. So a list that sets it is written at the
    /// major such engines refuse, as a list holding fences is.
    #[serde(default, skip_serializing_if = "is_false")]
    pub mutation_tokens: bool,
}

/// For `skip_serializing_if`: a flag that is not set is not written.
fn is_false(flag: &bool) -> bool {
    !flag
}

impl Idempotency {
    /// Nothing recorded and nothing expired: the list carries no field.
    pub fn is_empty(&self) -> bool {
        !self.holds_tokens()
            && self.expired_through_ms.is_none()
            && self.ttl_ms.is_none()
            && !self.mutation_tokens
    }

    /// Whether the list must be written at the major engines unaware of
    /// fences and WAL tokens refuse: it holds a fence, or a mutation has
    /// been planned under a token (see [`Self::mutation_tokens`]).
    pub fn needs_fences_major(&self) -> bool {
        self.holds_fences() || self.mutation_tokens
    }

    /// Whether any token is held. A list holding one is written at the
    /// format major that engines unaware of tokens refuse (see
    /// [`super::manifest::list::FORMAT_VERSION`]).
    pub fn holds_tokens(&self) -> bool {
        !self.keys.is_empty() || !self.sequences.is_empty() || self.holds_fences()
    }

    /// Whether any fence token is held. A list holding one is written at
    /// the format major that engines unaware of fences refuse (see
    /// [`super::manifest::list::FORMAT_VERSION_FENCES`]).
    pub fn holds_fences(&self) -> bool {
        !self.fences.is_empty()
    }

    /// Whether manifest `manifest_id` recorded a token: the commit that
    /// wrote it carried one.
    pub(crate) fn recorded_in(&self, manifest_id: u64) -> bool {
        self.keys.values().any(|e| e.manifest_id == manifest_id)
            || self
                .sequences
                .values()
                .chain(self.fences.values())
                .any(|e| e.manifest_id == manifest_id)
    }

    /// The entry `token`'s scope holds, with the number `token` asks about:
    /// a sequence's from [`Self::sequences`], a fence's from
    /// [`Self::fences`]. `None` for a key, or a scope not held.
    fn scope_entry(&self, token: IdempotencyToken<'_>) -> Option<(&SeqEntry, u64)> {
        let (scope, number) = token.scope_number()?;
        let entries = if token.is_fence() {
            &self.fences
        } else {
            &self.sequences
        };
        entries.get(scope).map(|e| (e, number))
    }

    /// Whether the write `token` names was already applied: the key is held,
    /// or the scope holds its number or a later one. Refused when the held
    /// entry is for that very write but recorded a different row count:
    /// the call is not a retry of it. A scope already past the number keeps
    /// no count for it, so there is nothing to compare.
    ///
    /// A fence is refused as fenced when the scope holds a later epoch; within
    /// its own epoch it works as a sequence. A mutation step (see
    /// [`OwnedToken::for_mutation_step`]) is only checked for a later epoch,
    /// and never reads as committed.
    pub(crate) fn committed(&self, token: &OwnedToken) -> Result<bool, TokenRefused> {
        if let IdempotencyToken::Fence { scope, epoch, .. } = token.as_token() {
            self.check_fence(scope, epoch)
                .map_err(TokenRefused::Fenced)?;
        }
        if token.role == TokenRole::MutationStep {
            return Ok(false);
        }
        let recorded_rows = match token.as_token() {
            IdempotencyToken::Key(key) => self.keys.get(key).map(|e| e.rows),
            scoped => match self.scope_entry(scoped) {
                Some((e, number)) if e.seq > number => return Ok(true),
                Some((e, number)) if e.seq == number => Some(e.rows),
                _ => None,
            },
        };
        match recorded_rows {
            None => Ok(false),
            Some(recorded_rows) if recorded_rows == token.rows => Ok(true),
            Some(recorded_rows) => Err(TokenRefused::Reused(TokenReused {
                token: token.as_token().describe(),
                recorded_rows,
                rows: token.rows,
            })),
        }
    }

    /// Refused when the table holds a later epoch than `epoch` for `scope`:
    /// the writer of `epoch` has been replaced.
    pub(crate) fn check_fence(&self, scope: &str, epoch: u32) -> Result<(), Fenced> {
        match self.fences.get(scope) {
            Some(e) if epoch_of(e.seq) > u64::from(epoch) => Err(Fenced {
                scope: scope.to_owned(),
                held_epoch: epoch_of(e.seq),
                epoch,
            }),
            _ => Ok(()),
        }
    }

    /// Whether `token` is a fence whose writer the table has replaced: its
    /// scope holds a later epoch. False for a key and a sequence, which name
    /// no writer, and for a later commit of the same writer.
    pub(crate) fn fenced_off(&self, token: IdempotencyToken<'_>) -> bool {
        match token {
            IdempotencyToken::Fence { scope, epoch, .. } => self.check_fence(scope, epoch).is_err(),
            IdempotencyToken::Key(_) | IdempotencyToken::Sequence { .. } => false,
        }
    }

    /// Record `token` as committed in manifest `manifest_id` at `now_ms`,
    /// and `ttl` as the retention of every entry.
    pub(crate) fn record(
        &mut self,
        token: &OwnedToken,
        manifest_id: u64,
        now_ms: u64,
        ttl: Duration,
    ) {
        let rows = token.rows;
        match (token.as_token(), token.as_token().scope_number()) {
            (IdempotencyToken::Key(key), _) => {
                self.keys.insert(
                    key.to_owned(),
                    TokenEntry {
                        manifest_id,
                        committed_ms: now_ms,
                        rows,
                    },
                );
            }
            (scoped, Some((scope, number))) => {
                let entries = if scoped.is_fence() {
                    &mut self.fences
                } else {
                    &mut self.sequences
                };
                // A mutation step may commit after a later commit of its
                // writer; the scope keeps the later number.
                if entries.get(scope).is_none_or(|e| e.seq <= number) {
                    entries.insert(
                        scope.to_owned(),
                        SeqEntry {
                            seq: number,
                            manifest_id,
                            committed_ms: now_ms,
                            rows,
                        },
                    );
                }
            }
            (_, None) => {}
        }
        self.ttl_ms = Some(u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX));
    }

    /// Drop the entries older than [`Self::ttl_ms`] at `now_ms` (none when
    /// it is zero), then the oldest keys past `key_cap`, raising
    /// [`Self::expired_through_ms`] to the newest one dropped. Entries
    /// recorded in manifest `writing_id`, the list being written, always
    /// stay: the commit carrying a token must publish it, however short the
    /// ttl or however far another writer's clock runs ahead. A fence entry
    /// holding an epoch above zero never expires (see the module docs).
    pub(crate) fn expire(&mut self, now_ms: u64, key_cap: usize, writing_id: u64) {
        let mut newest_dropped = self.expired_through_ms;
        let mut note = |committed_ms: u64| {
            newest_dropped = Some(newest_dropped.map_or(committed_ms, |n| n.max(committed_ms)));
        };
        let ttl_ms = self.ttl_ms.unwrap_or(0);
        if ttl_ms > 0 {
            let live = |manifest_id: u64, committed_ms: u64| {
                manifest_id >= writing_id || now_ms.saturating_sub(committed_ms) < ttl_ms
            };
            self.keys.retain(|_, e| {
                let keep = live(e.manifest_id, e.committed_ms);
                if !keep {
                    note(e.committed_ms);
                }
                keep
            });
            self.sequences.retain(|_, e| {
                let keep = live(e.manifest_id, e.committed_ms);
                if !keep {
                    note(e.committed_ms);
                }
                keep
            });
            self.fences.retain(|_, e| {
                let keep = epoch_of(e.seq) > 0 || live(e.manifest_id, e.committed_ms);
                if !keep {
                    note(e.committed_ms);
                }
                keep
            });
        }
        if self.keys.len() > key_cap {
            let mut by_age: Vec<(u64, String)> = self
                .keys
                .iter()
                .filter(|(_, e)| e.manifest_id < writing_id)
                .map(|(key, e)| (e.committed_ms, key.clone()))
                .collect();
            by_age.sort_unstable();
            let excess = self.keys.len() - key_cap;
            for (committed_ms, key) in by_age.into_iter().take(excess) {
                self.keys.remove(&key);
                note(committed_ms);
            }
        }
        self.expired_through_ms = newest_dropped;
        if !self.holds_tokens() {
            self.ttl_ms = None;
        }
    }

    /// Whether retention dropped an entry committed at or after `since_ms`,
    /// so a token committed then may be gone from the list.
    pub(crate) fn dropped_since(&self, since_ms: u64) -> bool {
        self.expired_through_ms.is_some_and(|w| w >= since_ms)
    }

    /// What the list knows of `token`, for a caller whose write could not
    /// have committed before `since_ms`.
    ///
    /// Refused for a fence whose writer the table has replaced: the scope's
    /// entry now holds the later epoch's number, which says nothing of
    /// whether this writer's write landed before the takeover, and a resend
    /// is refused too.
    pub(crate) fn status(
        &self,
        token: IdempotencyToken<'_>,
        since_ms: u64,
    ) -> Result<TokenStatus, Fenced> {
        if let IdempotencyToken::Fence { scope, epoch, .. } = token {
            self.check_fence(scope, epoch)?;
        }
        let held = match token {
            IdempotencyToken::Key(key) => self.keys.get(key).map(|e| TokenStatus::Committed {
                manifest_id: e.manifest_id,
                committed_ms: e.committed_ms,
                seq: None,
            }),
            scoped => match self.scope_entry(scoped) {
                Some((e, number)) if e.seq >= number => Some(TokenStatus::Committed {
                    manifest_id: e.manifest_id,
                    committed_ms: e.committed_ms,
                    seq: Some(e.seq),
                }),
                // The scope is held at an earlier number, and its numbers
                // rise: this one has not committed.
                Some(_) => return Ok(TokenStatus::Absent),
                None => None,
            },
        };
        Ok(match held {
            Some(status) => status,
            None if self.dropped_since(since_ms) => TokenStatus::Expired,
            None => TokenStatus::Absent,
        })
    }
}

/// Milliseconds since the Unix epoch, as entries record them.
pub(crate) fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    const DAY_MS: u64 = 24 * 60 * 60 * 1000;
    const WEEK: Duration = Duration::from_millis(7 * DAY_MS);

    fn key(key: &str, rows: u64) -> OwnedToken {
        IdempotencyToken::Key(key).to_owned_token(rows)
    }

    fn seq(scope: &str, seq: u64, rows: u64) -> OwnedToken {
        IdempotencyToken::Sequence { scope, seq }.to_owned_token(rows)
    }

    fn fence(scope: &str, epoch: u32, seq: u32, rows: u64) -> OwnedToken {
        IdempotencyToken::Fence { scope, epoch, seq }.to_owned_token(rows)
    }

    /// Within its epoch a fence works as a sequence: it skips its own number
    /// and every earlier one, and commits a later one. A later epoch commits
    /// whatever its `seq`, and from then on an earlier epoch is refused.
    #[test]
    fn a_fence_refuses_an_earlier_epoch_and_skips_within_its_own() {
        let mut map = Idempotency::default();
        map.record(&fence("s", 1, 3, 10), 1, 10, WEEK);
        assert_eq!(map.committed(&fence("s", 1, 3, 10)), Ok(true));
        assert_eq!(map.committed(&fence("s", 1, 1, 99)), Ok(true));
        assert!(matches!(
            map.committed(&fence("s", 1, 3, 11)),
            Err(TokenRefused::Reused(_))
        ));
        assert_eq!(map.committed(&fence("s", 1, 4, 10)), Ok(false));
        assert_eq!(map.committed(&fence("s", 2, 0, 10)), Ok(false));

        map.record(&fence("s", 2, 0, 0), 2, 20, WEEK);
        assert_eq!(
            map.committed(&fence("s", 1, 4, 10)),
            Err(TokenRefused::Fenced(Fenced {
                scope: "s".to_owned(),
                held_epoch: 2,
                epoch: 1,
            }))
        );
        assert!(map.fenced_off(IdempotencyToken::Fence {
            scope: "s",
            epoch: 1,
            seq: 9
        }));
        assert!(!map.fenced_off(IdempotencyToken::Fence {
            scope: "s",
            epoch: 2,
            seq: 0
        }));
        assert!(!map.fenced_off(IdempotencyToken::Sequence { scope: "s", seq: 1 }));
        assert!(!map.fenced_off(IdempotencyToken::Key("s")));
        assert_eq!(
            map.status(
                IdempotencyToken::Fence {
                    scope: "s",
                    epoch: 2,
                    seq: 0
                },
                0
            ),
            Ok(TokenStatus::Committed {
                manifest_id: 2,
                committed_ms: 20,
                seq: Some(fence_number(2, 0)),
            }),
            "the status reports the pair as one number"
        );
        assert_eq!(
            map.status(
                IdempotencyToken::Fence {
                    scope: "s",
                    epoch: 1,
                    seq: 9
                },
                0
            ),
            Err(Fenced {
                scope: "s".to_owned(),
                held_epoch: 2,
                epoch: 1,
            }),
            "a replaced writer's write is not reported committed: the held number is the later \
             epoch's, and says nothing of whether this one landed"
        );
    }

    /// The takeover's own number does not matter: a writer of an earlier
    /// epoch is refused even when its `seq` equals, or passes, the one the
    /// takeover committed. With a single number, a frozen writer's commit
    /// equal to the takeover's would be skipped and reported as committed.
    #[test]
    fn an_earlier_epoch_is_refused_whatever_its_seq() {
        let mut map = Idempotency::default();
        map.record(&fence("s", 2, 101, 0), 1, 10, WEEK);
        for seq in [0, 101, u32::MAX] {
            assert!(
                matches!(
                    map.committed(&fence("s", 1, seq, 0)),
                    Err(TokenRefused::Fenced(_))
                ),
                "epoch 1 seq {seq}"
            );
        }
    }

    /// A mutation step is checked only for a later epoch: a later commit of
    /// its own writer neither skips nor refuses it, and recording it keeps
    /// the scope's later number.
    #[test]
    fn a_mutation_step_is_refused_only_by_a_later_epoch() {
        let mut map = Idempotency::default();
        map.record(&fence("s", 1, 8, 1), 1, 10, WEEK);
        let step = fence("s", 1, 7, 1).for_mutation_step();
        assert_eq!(
            map.committed(&step),
            Ok(false),
            "seq 7 under 8: not skipped"
        );
        map.record(&step, 2, 20, WEEK);
        assert_eq!(
            map.fences.get("s").map(|e| e.seq),
            Some(fence_number(1, 8)),
            "the scope keeps the later number"
        );
        let sequence_step = seq("q", 1, 1).for_mutation_step();
        map.record(&seq("q", 5, 1), 3, 30, WEEK);
        assert_eq!(map.committed(&sequence_step), Ok(false));

        map.record(&fence("s", 2, 0, 0), 4, 40, WEEK);
        assert!(matches!(map.committed(&step), Err(TokenRefused::Fenced(_))));
    }

    /// A list that does not hold a token rules its commit out, except for a
    /// mutation step, which reads as not committed even when held.
    #[test]
    fn only_a_mutation_steps_absence_shows_nothing() {
        let mut map = Idempotency::default();
        let step = seq("q", 1, 1).for_mutation_step();
        map.record(&step, 1, 10, WEEK);
        assert_eq!(map.committed(&step), Ok(false), "held, still not committed");
        assert!(!step.absence_rules_out_publish());
        for token in [seq("q", 1, 1), fence("s", 1, 1, 1), key("k", 1)] {
            assert!(token.absence_rules_out_publish(), "{token:?}");
        }
    }

    /// A fence entry past epoch zero outlives the token retention: an
    /// expired entry would read as absent, and a replaced writer would
    /// commit again. An entry at epoch zero, which refuses nobody, and a
    /// sequence entry expire as before.
    #[test]
    fn a_fence_entry_past_epoch_zero_never_expires() {
        let mut map = Idempotency::default();
        map.record(&fence("taken", 2, 0, 0), 1, DAY_MS, WEEK);
        map.record(&fence("first", 0, 3, 1), 1, DAY_MS, WEEK);
        map.record(&seq("loader", 3, 1), 1, DAY_MS, WEEK);
        map.expire(1_000 * DAY_MS, MAX_KEY_ENTRIES, 2);
        assert!(matches!(
            map.committed(&fence("taken", 1, 5, 1)),
            Err(TokenRefused::Fenced(_))
        ));
        assert_eq!(
            map.fences.keys().map(String::as_str).collect::<Vec<_>>(),
            ["taken"]
        );
        assert!(map.sequences.is_empty(), "the sequence expired");
    }

    /// A sequence and a fence of one scope name are apart: a sequence
    /// number of `1 << 32` or more (a millisecond clock, say) is not read
    /// as a fence epoch, so it neither refuses a fence nor outlives its
    /// retention, and a fence's number is not read as a sequence's.
    #[test]
    fn a_sequence_and_a_fence_of_one_scope_name_are_apart() {
        const CLOCK_SEQ: u64 = 1_765_000_000_000;
        let mut map = Idempotency::default();
        map.record(&seq("s", CLOCK_SEQ, 1), 1, DAY_MS, WEEK);
        assert_eq!(
            map.committed(&fence("s", 1, 0, 1)),
            Ok(false),
            "not fenced by the sequence"
        );
        map.record(&fence("s", 1, 0, 1), 2, DAY_MS, WEEK);
        assert_eq!(
            map.committed(&seq("s", CLOCK_SEQ + 1, 1)),
            Ok(false),
            "not skipped by the fence"
        );
        assert_eq!(map.committed(&seq("s", CLOCK_SEQ, 1)), Ok(true));
        map.expire(1_000 * DAY_MS, MAX_KEY_ENTRIES, 3);
        assert!(map.sequences.is_empty(), "the sequence expires as before");
        assert_eq!(map.fences.len(), 1, "the fence at epoch 1 is kept");
    }

    #[test]
    fn a_key_is_committed_once_recorded() {
        let mut map = Idempotency::default();
        assert_eq!(map.committed(&key("k", 3)), Ok(false));
        assert_eq!(map.status("k".into(), 0), Ok(TokenStatus::Absent));
        map.record(&key("k", 3), 7, 1_000, WEEK);
        assert_eq!(map.committed(&key("k", 3)), Ok(true));
        assert_eq!(
            map.status("k".into(), 0),
            Ok(TokenStatus::Committed {
                manifest_id: 7,
                committed_ms: 1_000,
                seq: None
            })
        );
    }

    #[test]
    fn a_held_key_reused_with_other_rows_is_refused() {
        let mut map = Idempotency::default();
        map.record(&key("order-1", 1_000), 7, 1_000, WEEK);
        assert_eq!(
            map.committed(&key("order-1", 1_500)),
            Err(TokenRefused::Reused(TokenReused {
                token: "\"order-1\"".to_owned(),
                recorded_rows: 1_000,
                rows: 1_500,
            })),
            "a retry carrying more rows would drop the 500 the first write did not"
        );
        assert_eq!(map.committed(&key("order-1", 1_000)), Ok(true));
    }

    #[test]
    fn a_sequence_skips_its_number_and_every_earlier_one() {
        let mut map = Idempotency::default();
        map.record(&seq("s", 3, 10), 1, 10, WEEK);
        assert_eq!(
            map.committed(&seq("s", 1, 99)),
            Ok(true),
            "an earlier number keeps no row count to compare"
        );
        assert_eq!(map.committed(&seq("s", 3, 10)), Ok(true));
        assert_eq!(
            map.committed(&seq("s", 3, 11)),
            Err(TokenRefused::Reused(TokenReused {
                token: "\"s\" seq 3".to_owned(),
                recorded_rows: 10,
                rows: 11,
            }))
        );
        assert_eq!(map.committed(&seq("s", 4, 10)), Ok(false));
        assert_eq!(
            map.committed(&seq("t", 1, 10)),
            Ok(false),
            "scopes are independent"
        );
        map.record(&seq("s", 5, 10), 2, 20, WEEK);
        assert_eq!(
            map.status(IdempotencyToken::Sequence { scope: "s", seq: 1 }, 0),
            Ok(TokenStatus::Committed {
                manifest_id: 2,
                committed_ms: 20,
                seq: Some(5)
            }),
            "status names the scope's latest number"
        );
    }

    #[test]
    fn a_sequence_number_past_the_scope_reads_absent() {
        let mut map = Idempotency::default();
        map.record(&seq("loader", 4, 10), 1, 10, WEEK);
        assert_eq!(
            map.status(
                IdempotencyToken::Sequence {
                    scope: "loader",
                    seq: 5
                },
                0
            ),
            Ok(TokenStatus::Absent),
            "the scope holds 4, so 5 has not committed"
        );
        map.expired_through_ms = Some(5);
        assert_eq!(
            map.status(
                IdempotencyToken::Sequence {
                    scope: "loader",
                    seq: 5
                },
                0
            ),
            Ok(TokenStatus::Absent),
            "a held scope's numbers rise, so expiry cannot hide 5"
        );
    }

    #[test]
    fn expiry_drops_old_entries_and_raises_the_watermark() {
        let mut map = Idempotency::default();
        map.record(&key("old", 1), 1, DAY_MS, WEEK);
        map.record(&seq("s", 1, 1), 1, 2 * DAY_MS, WEEK);
        map.record(&key("new", 1), 2, 9 * DAY_MS, WEEK);
        map.expire(10 * DAY_MS, MAX_KEY_ENTRIES, 3);
        assert_eq!(map.committed(&key("old", 1)), Ok(false));
        assert!(map.sequences.is_empty());
        assert_eq!(map.committed(&key("new", 1)), Ok(true));
        assert_eq!(map.expired_through_ms, Some(2 * DAY_MS));
        assert_eq!(map.status("old".into(), 0), Ok(TokenStatus::Expired));
        assert_eq!(
            map.status("old".into(), 2 * DAY_MS),
            Ok(TokenStatus::Expired),
            "a write marked at the newest expired entry may be that entry"
        );
        assert_eq!(
            map.status("never".into(), 3 * DAY_MS),
            Ok(TokenStatus::Absent),
            "nothing at or after since_ms was dropped"
        );
    }

    #[test]
    fn the_latest_recording_commit_sets_the_retention_for_every_entry() {
        let mut map = Idempotency::default();
        map.record(&key("a", 1), 1, 0, WEEK);
        map.record(&key("b", 1), 2, 0, Duration::from_millis(DAY_MS));
        assert_eq!(map.ttl_ms, Some(DAY_MS));
        map.expire(2 * DAY_MS, MAX_KEY_ENTRIES, 3);
        assert!(
            !map.holds_tokens(),
            "the list's one-day retention drops a, recorded under a week"
        );
        assert_eq!(map.ttl_ms, None, "no token left to keep");
    }

    #[test]
    fn retention_is_the_lists_not_the_committing_handles() {
        let mut map = Idempotency::default();
        map.record(&key("k", 1), 1, 0, WEEK);
        // A commit that records no token applies the list's retention,
        // whatever its own handle's.
        map.expire(2 * DAY_MS, MAX_KEY_ENTRIES, 2);
        assert_eq!(map.committed(&key("k", 1)), Ok(true));
    }

    #[test]
    fn a_zero_ttl_keeps_entries_forever() {
        let mut map = Idempotency::default();
        map.record(&key("k", 1), 1, 0, Duration::ZERO);
        map.expire(1_000 * DAY_MS, MAX_KEY_ENTRIES, 2);
        assert_eq!(map.committed(&key("k", 1)), Ok(true));
        assert_eq!(map.expired_through_ms, None);
    }

    #[test]
    fn the_key_cap_drops_the_oldest_first() {
        let mut map = Idempotency::default();
        for (i, k) in ["a", "b", "c", "d"].into_iter().enumerate() {
            map.record(&key(k, 1), 1, 100 - i as u64, Duration::ZERO);
        }
        map.record(&seq("s", 1, 1), 1, 1, Duration::ZERO);
        map.expire(200, 2, 2);
        assert_eq!(
            map.keys.keys().map(String::as_str).collect::<Vec<_>>(),
            ["a", "b"],
            "the two newest keys stay"
        );
        assert_eq!(map.sequences.len(), 1, "sequences are not capped");
        assert_eq!(map.expired_through_ms, Some(98));
    }

    #[test]
    fn the_list_being_written_keeps_the_entries_it_records() {
        let ms = Duration::from_millis(1);
        let mut map = Idempotency::default();
        map.record(&key("older", 1), 4, 0, ms);
        map.record(&key("mine", 1), 5, 0, ms);
        map.record(&seq("s", 3, 1), 5, 0, ms);
        map.expire(DAY_MS, MAX_KEY_ENTRIES, 5);
        assert_eq!(map.committed(&key("older", 1)), Ok(false));
        assert_eq!(
            map.committed(&key("mine", 1)),
            Ok(true),
            "past its ttl, but this list records it"
        );
        assert_eq!(map.committed(&seq("s", 3, 1)), Ok(true));
        assert_eq!(map.expired_through_ms, Some(0));

        // A writer whose clock runs behind records the oldest key; the cap
        // drops another.
        let mut map = Idempotency::default();
        map.record(&key("ahead-1", 1), 1, 500, Duration::ZERO);
        map.record(&key("ahead-2", 1), 2, 600, Duration::ZERO);
        map.record(&key("behind", 1), 3, 100, Duration::ZERO);
        map.expire(100, 2, 3);
        assert_eq!(
            map.keys.keys().map(String::as_str).collect::<Vec<_>>(),
            ["ahead-2", "behind"]
        );
    }

    #[test]
    fn an_emptied_map_keeps_its_watermark_but_holds_no_tokens() {
        let mut map = Idempotency::default();
        map.record(&key("k", 1), 1, 0, Duration::from_millis(1));
        map.expire(DAY_MS, MAX_KEY_ENTRIES, 2);
        assert!(!map.holds_tokens());
        assert!(!map.is_empty());
        assert_eq!(map.status("k".into(), 0), Ok(TokenStatus::Expired));
    }

    #[test]
    fn an_empty_map_serializes_to_nothing() {
        assert_eq!(
            serde_json::to_string(&Idempotency::default()).expect("encode"),
            "{}"
        );
    }

    #[test]
    fn a_key_entry_is_one_string_in_the_list() {
        let mut map = Idempotency::default();
        map.record(&key("k", 12), 7, 1_000, WEEK);
        let text = serde_json::to_string(&map).expect("encode");
        assert_eq!(text, r#"{"keys":{"k":"7 1000 12"},"ttl_ms":604800000}"#);
        assert_eq!(
            serde_json::from_str::<Idempotency>(&text).expect("decode"),
            map
        );
        for bad in [r#""7 1000""#, r#""7 1000 12 9""#, r#""7 x 12""#, r#""""#] {
            assert!(
                serde_json::from_str::<TokenEntry>(bad).is_err(),
                "{bad} is not an entry"
            );
        }
    }
}
