// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A part's rollups in an object of their own: what the list knows of each
//! column of the part without loading it. The bounds and null counts folded
//! over the part's superfiles and, per full-text column, the term range the
//! list-level pruner reads and the token totals queries score with.
//!
//! The list is rewritten whole at every commit, and a writer that loses a
//! commit race reads it whole again before it retries. A part's rollups
//! grow with the table's columns, so on a wide table they were nearly all
//! of the list, and both costs grew with parts times columns: a commit
//! rewrote every part's rollups to add one part's superfiles, and a loser
//! re-read them all. Out here, a part's rollups are written once, when the
//! part is, and a handle reads them once and keeps them by content hash:
//! the list carries their address, and a refresh reads only the rollups of
//! parts it has not seen.
//!
//! Rollups no larger than [`INLINE_ROLLUPS_MAX_BYTES`] stay inline in the
//! list, as every list before major 4 carries them: on a narrow table they
//! cost the list less than an object and a request of their own would.
//!
//! Layout, little-endian:
//!
//! ```text
//! "IROL" | u32 version | 16 bytes part id | u64 length of the bounds
//! the bounds as one Arrow IPC stream, the list's inline form
//! the full-text facts as JSON, the list's inline form
//! ```
//!
//! Version 1 held the bounds alone, with no length before them, and left the
//! full-text facts in the list: on a table with hundreds of full-text columns
//! they were then nearly all of it. Such an object is still read, and the
//! next commit replaces it with one that holds both.
//!
//! The list's major did not move with version 2. An engine that knows only
//! version 1 refuses the object, and so treats the part as one whose rollups
//! it could not read ([`RollupsAt::Unread`]): it keeps the part in every
//! prune, takes the token totals from the part itself, never rewrites the
//! part, and carries the reference over. It answers right, reading more, and
//! loses nothing of the object.
//!
//! The part id is the part's own random id, so a rebuild never writes an
//! object byte-identical to an earlier one: its name is its content hash,
//! a PUT of a name that exists is skipped, and the earlier object may
//! already be queued for deletion.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use thiserror::Error;
use uuid::Uuid;

use crate::{
    superfile::fts::reader::ColumnLengthStats,
    supertable::{
        manifest::{
            encoding::{
                BoundRowsError, decode_scalar_stats, encode_scalar_stats, require_single_row_bounds,
            },
            list::{FtsSummaryAgg, ScalarStatsAgg, decode_text_facts, encode_text_facts},
            part::{ContentHash, PartId},
        },
        schema::FieldId,
    },
};

/// Storage directory of the rollups objects, beside the parts.
pub const MANIFEST_ROLLUPS_DIR: &str = "manifest-rollups";

/// The most bytes a part's encoded rollups may hold and still stay inline in
/// the list, bounds and full-text facts together. A rollup takes a few
/// hundred bytes a column, so this keeps a table of up to several dozen
/// columns as it was, and moves a wider one's out.
pub const INLINE_ROLLUPS_MAX_BYTES: usize = 16 * 1024;

/// The first four bytes of a rollups object.
const MAGIC: &[u8; 4] = b"IROL";
/// The layout version this engine writes: bounds and full-text facts.
const VERSION: u32 = 2;
/// The layout version that held the bounds alone. Read, never written.
const VERSION_BOUNDS_ONLY: u32 = 1;
/// Width of a little-endian `u32`.
const U32_BYTES: usize = 4;
/// Width of a little-endian `u64`.
const U64_BYTES: usize = 8;
/// The part id on the wire.
const ID_BYTES: usize = 16;
/// Magic, the version and the part id.
const HEADER_BYTES: usize = MAGIC.len() + U32_BYTES + ID_BYTES;

/// Where a rollups object with content hash `hash` lives.
pub fn rollups_uri(hash: &ContentHash) -> String {
    format!("{MANIFEST_ROLLUPS_DIR}/roll-{}.bin", hash.to_hex())
}

/// A rollups object's address, as the list entry names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RollupsRef {
    pub uri: String,
    pub content_hash: ContentHash,
    pub size_bytes: u64,
}

/// Where a part's rollups live.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum RollupsAt {
    /// In the list entry itself: rollups no larger than
    /// [`INLINE_ROLLUPS_MAX_BYTES`], and every part of a list before major 4.
    #[default]
    Inline,
    /// In their own object, which this handle read into the entry.
    Stored(RollupsRef),
    /// The bounds in their own object, which this handle read into the
    /// entry, and the full-text facts in the list entry: an object of the
    /// layout before this one. The next commit moves both into a new object.
    StoredBounds(RollupsRef),
    /// In their own object, which this handle could not read. The entry
    /// carries no rollups, so every prune keeps the part; a commit carries
    /// the reference over as it is and never rewrites the part, since the
    /// rollups it would fold from what it sees would leave out the part's
    /// earlier superfiles.
    Unread(RollupsRef),
}

impl RollupsAt {
    /// The object the list names, when the rollups live in one.
    pub fn reference(&self) -> Option<&RollupsRef> {
        match self {
            Self::Inline => None,
            Self::Stored(reference) | Self::StoredBounds(reference) | Self::Unread(reference) => {
                Some(reference)
            }
        }
    }

    /// Whether the object holds the full-text facts too, so the list names
    /// them and carries none.
    pub fn holds_text(&self) -> bool {
        matches!(self, Self::Stored(_))
    }

    /// Whether this handle could not read the part's rollups.
    pub fn is_unread(&self) -> bool {
        matches!(self, Self::Unread(_))
    }
}

/// A part's per-column full-text facts, as its list entry holds them.
#[derive(Debug, Clone, PartialEq)]
pub struct TextFacts {
    /// Each column's [`FtsSummaryAgg`], which the list-level pruner reads.
    pub summaries: Arc<BTreeMap<FieldId, FtsSummaryAgg>>,
    /// Each column's token totals, which queries score with; `None` when a
    /// superfile's are unknown.
    pub length_totals: Option<Arc<BTreeMap<FieldId, ColumnLengthStats>>>,
}

/// What a rollups object holds.
#[derive(Debug)]
pub struct Rollups {
    pub bounds: HashMap<FieldId, ScalarStatsAgg>,
    /// `None` for an object of the layout that left them in the list.
    pub text: Option<TextFacts>,
}

/// Why a part's rollups could not be encoded.
#[derive(Debug, Error)]
pub enum RollupsEncodeError {
    #[error(transparent)]
    Bounds(#[from] BoundRowsError),
    #[error("full-text facts encode failed: {0}")]
    Text(#[from] serde_json::Error),
}

/// Why a rollups object could not be read.
#[derive(Debug, Clone, Error)]
pub enum RollupsError {
    #[error("rollups object truncated: {had} bytes, its header needs {HEADER_BYTES}")]
    Truncated { had: usize },
    #[error("rollups object does not start with its magic")]
    BadMagic,
    #[error("rollups object version {0} is newer than this engine reads")]
    Version(u32),
    #[error("rollups object written for part {written_for}, read for part {part}")]
    NotItsPart { written_for: Uuid, part: Uuid },
    #[error("rollups object: {0}")]
    Decode(String),
}

/// Encode part `part_id`'s `bounds` and full-text facts, or `None` when they
/// are small enough to stay inline in the list ([`INLINE_ROLLUPS_MAX_BYTES`]).
/// A bound that is not one row is refused, as the list refuses it inline.
pub fn encode(
    part_id: PartId,
    bounds: &HashMap<FieldId, ScalarStatsAgg>,
    summaries: &BTreeMap<FieldId, FtsSummaryAgg>,
    length_totals: Option<&BTreeMap<FieldId, ColumnLengthStats>>,
) -> Result<Option<Vec<u8>>, RollupsEncodeError> {
    require_single_row_bounds(bounds)?;
    let ipc = encode_scalar_stats(bounds);
    let text = encode_text_facts(summaries, length_totals)?;
    if ipc.len() + text.len() <= INLINE_ROLLUPS_MAX_BYTES {
        return Ok(None);
    }
    let mut bytes = Vec::with_capacity(HEADER_BYTES + U64_BYTES + ipc.len() + text.len());
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(part_id.0.as_bytes());
    bytes.extend_from_slice(&(ipc.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&ipc);
    bytes.extend_from_slice(&text);
    Ok(Some(bytes))
}

/// The rollups `bytes` hold, checked to be part `part_id`'s.
pub fn parse(bytes: &[u8], part_id: PartId) -> Result<Rollups, RollupsError> {
    if bytes.len() < HEADER_BYTES {
        return Err(RollupsError::Truncated { had: bytes.len() });
    }
    let (magic, rest) = bytes.split_at(MAGIC.len());
    if magic != MAGIC {
        return Err(RollupsError::BadMagic);
    }
    let (version, rest) = rest.split_at(U32_BYTES);
    let version = u32::from_le_bytes(version.try_into().map_err(|_| RollupsError::BadMagic)?);
    if version != VERSION && version != VERSION_BOUNDS_ONLY {
        return Err(RollupsError::Version(version));
    }
    let (id, body) = rest.split_at(ID_BYTES);
    let written_for = Uuid::from_slice(id).map_err(|e| RollupsError::Decode(e.to_string()))?;
    if written_for != part_id.0 {
        return Err(RollupsError::NotItsPart {
            written_for,
            part: part_id.0,
        });
    }
    let (ipc, text) = if version == VERSION_BOUNDS_ONLY {
        (body, None)
    } else {
        let (ipc, text) = split_body(body)?;
        let text = decode_text_facts(text).map_err(|e| RollupsError::Decode(e.to_string()))?;
        (ipc, Some(text))
    };
    let bounds = decode_scalar_stats(ipc, None).map_err(|e| RollupsError::Decode(e.to_string()))?;
    Ok(Rollups { bounds, text })
}

/// The bounds and the full-text facts of a version 2 object, from the length
/// before the bounds.
fn split_body(body: &[u8]) -> Result<(&[u8], &[u8]), RollupsError> {
    let truncated = || {
        RollupsError::Decode(format!(
            "{} bytes after the header do not hold the bounds",
            body.len()
        ))
    };
    let (length, rest) = body
        .split_first_chunk::<U64_BYTES>()
        .ok_or_else(truncated)?;
    let length = usize::try_from(u64::from_le_bytes(*length)).map_err(|_| truncated())?;
    rest.split_at_checked(length).ok_or_else(truncated)
}

/// An object of the layout that held the bounds alone, for the tests of
/// reading one.
#[cfg(test)]
pub(crate) fn encode_bounds_only(
    part_id: PartId,
    bounds: &HashMap<FieldId, ScalarStatsAgg>,
) -> Vec<u8> {
    let mut bytes = MAGIC.to_vec();
    bytes.extend_from_slice(&VERSION_BOUNDS_ONLY.to_le_bytes());
    bytes.extend_from_slice(part_id.0.as_bytes());
    bytes.extend_from_slice(&encode_scalar_stats(bounds));
    bytes
}

#[cfg(test)]
mod tests {
    use arrow_array::{ArrayRef, Int64Array};

    use super::*;
    use crate::supertable::manifest::encoding::EncodeError;

    /// Columns enough that their rollups pass the inline cap.
    const WIDE_COLUMNS: u32 = 400;
    /// A few columns, whose rollups stay inline.
    const NARROW_COLUMNS: u32 = 3;
    /// Full-text columns enough that their facts alone pass the inline cap.
    const WIDE_TEXT_COLUMNS: u32 = 400;
    /// Where the test's field ids start.
    const FIRST_FIELD: u32 = 1;

    /// One bound as a one-row array.
    fn bound(value: i64) -> ArrayRef {
        Arc::new(Int64Array::from(vec![value]))
    }

    /// Rollups of `columns` integer columns, each its own bounds.
    fn rollups(columns: u32) -> HashMap<FieldId, ScalarStatsAgg> {
        (FIRST_FIELD..FIRST_FIELD + columns)
            .map(|id| {
                (
                    FieldId(id),
                    ScalarStatsAgg {
                        min: bound(i64::from(id)),
                        max: bound(i64::from(id) * 2),
                        null_count: Some(u64::from(id)),
                        sum: None,
                        hll: None,
                        value_counts: None,
                    },
                )
            })
            .collect()
    }

    /// Full-text facts of `columns` columns, each its own terms and totals.
    fn text_facts(columns: u32) -> TextFacts {
        let ids = || (FIRST_FIELD..FIRST_FIELD + columns).map(FieldId);
        let totals = |id: FieldId| ColumnLengthStats {
            total_tokens: u64::from(id.0) * 3,
            n_scored_docs: u64::from(id.0),
        };
        TextFacts {
            summaries: Arc::new(
                ids()
                    .map(|id| {
                        let summary = FtsSummaryAgg {
                            term_bloom: None,
                            n_terms_distinct: u64::from(id.0),
                            term_range: Some((
                                format!("a{}", id.0).into_bytes(),
                                format!("z{}", id.0).into_bytes(),
                            )),
                            length_stats: Some(totals(id)),
                            baked_avgdl: None,
                        };
                        (id, summary)
                    })
                    .collect(),
            ),
            length_totals: Some(Arc::new(ids().map(|id| (id, totals(id))).collect())),
        }
    }

    /// [`encode`] over `text`.
    fn encode_with(
        part_id: PartId,
        bounds: &HashMap<FieldId, ScalarStatsAgg>,
        text: &TextFacts,
    ) -> Result<Option<Vec<u8>>, RollupsEncodeError> {
        encode(
            part_id,
            bounds,
            &text.summaries,
            text.length_totals.as_deref(),
        )
    }

    /// A wide part's rollups round-trip through their object, by column.
    #[test]
    fn a_wide_part_s_rollups_round_trip_through_their_object() {
        let part = PartId::new_v4();
        let written = rollups(WIDE_COLUMNS);
        let text = text_facts(NARROW_COLUMNS);
        let bytes = encode_with(part, &written, &text)
            .expect("one-row bounds")
            .expect("wide rollups go to an object");
        let parsed = parse(&bytes, part).expect("parse");
        assert_eq!(parsed.text, Some(text));
        let read = parsed.bounds;
        assert_eq!(read.len(), written.len());
        for (id, agg) in &written {
            let back = &read[id];
            assert_eq!(back.min.as_ref(), agg.min.as_ref(), "{id:?}");
            assert_eq!(back.max.as_ref(), agg.max.as_ref(), "{id:?}");
            assert_eq!(back.null_count, agg.null_count, "{id:?}");
        }
    }

    /// A narrow part's rollups stay inline in the list.
    #[test]
    fn a_narrow_part_s_rollups_stay_inline() {
        let encoded = encode_with(
            PartId::new_v4(),
            &rollups(NARROW_COLUMNS),
            &text_facts(NARROW_COLUMNS),
        )
        .expect("one-row bounds");
        assert!(encoded.is_none());
    }

    /// Full-text facts past the cap go to an object by themselves, however
    /// few bounds the part has, and unknown totals come back unknown.
    #[test]
    fn many_full_text_columns_go_to_an_object_on_their_own() {
        let part = PartId::new_v4();
        let mut text = text_facts(WIDE_TEXT_COLUMNS);
        text.length_totals = None;
        let bytes = encode_with(part, &rollups(NARROW_COLUMNS), &text)
            .expect("one-row bounds")
            .expect("wide full-text facts go to an object");
        let parsed = parse(&bytes, part).expect("parse");
        assert_eq!(parsed.text, Some(text));
        assert_eq!(parsed.bounds.len(), NARROW_COLUMNS as usize);
    }

    /// An object of the layout that held the bounds alone still reads, and
    /// says it holds no full-text facts.
    #[test]
    fn an_object_with_the_bounds_alone_still_reads() {
        let part = PartId::new_v4();
        let written = rollups(WIDE_COLUMNS);
        let parsed = parse(&encode_bounds_only(part, &written), part).expect("parse");
        assert_eq!(parsed.bounds, written);
        assert_eq!(parsed.text, None);
    }

    /// A bound that is not one row is refused, naming the bound, as the
    /// list refuses it for rollups it carries inline.
    #[test]
    fn a_bound_that_is_not_one_row_is_refused() {
        let mut written = rollups(WIDE_COLUMNS);
        written
            .get_mut(&FieldId(FIRST_FIELD))
            .expect("the first column")
            .max = Arc::new(Int64Array::from(vec![1, 2]));
        let err = encode_with(PartId::new_v4(), &written, &text_facts(NARROW_COLUMNS))
            .expect_err("a two-row bound");
        let RollupsEncodeError::Bounds(err) = err else {
            panic!("{err:?}");
        };
        assert_eq!(err.bound, "scalar_stats_agg.max");
        assert!(
            matches!(err.source, EncodeError::WrongRowCount(2)),
            "{err:?}"
        );
    }

    /// The same rollups written for two parts are two objects, and each is
    /// refused when read for the other part.
    #[test]
    fn an_object_names_its_part_and_is_refused_for_another() {
        let written = rollups(WIDE_COLUMNS);
        let (first, second) = (PartId::new_v4(), PartId::new_v4());
        let object = |part| {
            encode_with(part, &written, &text_facts(NARROW_COLUMNS))
                .expect("one-row bounds")
                .expect("object")
        };
        let (first_bytes, second_bytes) = (object(first), object(second));
        assert_ne!(
            ContentHash::of(&first_bytes),
            ContentHash::of(&second_bytes)
        );
        assert!(matches!(
            parse(&first_bytes, second),
            Err(RollupsError::NotItsPart { .. })
        ));
    }

    /// A short object, a foreign one and one of a newer layout are refused.
    #[test]
    fn a_malformed_object_is_refused() {
        let part = PartId::new_v4();
        let bytes = encode_with(part, &rollups(WIDE_COLUMNS), &text_facts(NARROW_COLUMNS))
            .expect("one-row bounds")
            .expect("object");
        assert!(matches!(
            parse(&bytes[..HEADER_BYTES - 1], part),
            Err(RollupsError::Truncated { .. })
        ));
        for cut in [HEADER_BYTES, HEADER_BYTES + U64_BYTES + 1, bytes.len() - 1] {
            assert!(
                matches!(parse(&bytes[..cut], part), Err(RollupsError::Decode(_))),
                "cut at {cut}"
            );
        }
        let mut foreign = bytes.clone();
        foreign[0] = b'X';
        assert!(matches!(parse(&foreign, part), Err(RollupsError::BadMagic)));
        let mut newer = bytes;
        newer[MAGIC.len()..MAGIC.len() + U32_BYTES].copy_from_slice(&(VERSION + 1).to_le_bytes());
        assert!(matches!(parse(&newer, part), Err(RollupsError::Version(_))));
    }
}
