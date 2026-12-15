// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Proofs, checked by Kani (`make kani`), that the LEB128 codec round-trips
//! every `u64` and decodes any bytes as their definition says, without a
//! panic, an overflow or an out-of-bounds read.
//!
//! The decoder reads term dictionaries, position runs and exception lists
//! from files whose checksums an object-store open does not verify, so
//! the bytes it sees can be anything. A unit test tries the values
//! someone thought of; these proofs check every `u64` and every byte
//! string the decoder can act on.
//!
//! No bound leaves a value out:
//! - The encoder's loop runs once per 7 bits, at most 10 times for a
//!   `u64`, so every `u64` is checked.
//! - The decoder stops by its eleventh byte: it returns at the first byte
//!   with its high bit clear, and refuses an eleventh byte.
//!   [`decode_stops_by_its_eleventh_byte`] proves that a twelfth byte
//!   changes nothing.
//! - [`decode_reads_from_its_start`] proves that only the bytes from the
//!   start position on matter.
//! - [`decode_matches_the_definition`] checks every string of up to
//!   eleven bytes read from its start. Longer inputs and later starts
//!   rest on the decoder touching the bytes only through `get` at its
//!   position, which it steps by one.

use kani::{any, any_where};

use crate::utils::varint::{
    push_u64_varint, push_varint, read_u64_varint, read_varint, varint_len,
};

/// Most bytes one `u64` takes: 64 bits at 7 per byte.
const MAX_U64_BYTES: usize = 10;

/// Bytes a decode proof offers: one past the longest encoding, so the
/// decoder must also refuse an eleventh byte.
const DECODE_BYTES: usize = MAX_U64_BYTES + 1;

/// The high bit of a byte: set when another byte follows.
const HIGH_BIT: u8 = 1 << 7;

/// Value bits each byte carries.
const BITS_PER_BYTE: usize = 7;

/// Most bytes a writer proof's buffer holds before the write. Each length
/// up to it is tried in turn, at exact capacity, so the write must grow it.
/// The length stays concrete: a symbolic one costs the solver minutes.
const MAX_HELD_BYTES: usize = 2;

/// The value `bytes` begin with and its length, by the LEB128 definition:
/// byte `i` holds bits `7i..7i + 7`, the first byte with the high bit clear
/// is the last. `None` past [`MAX_U64_BYTES`] or 64 bits.
fn reference_decode(bytes: &[u8]) -> Option<(u64, usize)> {
    let mut value = 0u128;
    for (i, &b) in bytes.iter().take(MAX_U64_BYTES).enumerate() {
        value |= u128::from(b & !HIGH_BIT) << (BITS_PER_BYTE * i);
        if b & HIGH_BIT == 0 {
            return u64::try_from(value).ok().map(|v| (v, i + 1));
        }
    }
    None
}

/// What `read_u64_varint` returns from the start of `bytes`, with where
/// it stopped when it returned a value.
fn decode(bytes: &[u8]) -> Option<(u64, usize)> {
    let mut at = 0;
    read_u64_varint(bytes, &mut at).map(|v| (v, at))
}

/// Every `u64` encodes in the fewest bytes its bits need, as the definition
/// says, leaving the bytes before it alone. It decodes to itself, stops at
/// its last byte when another follows, and no shorter prefix decodes.
#[kani::proof]
#[kani::unwind(12)]
fn every_u64_round_trips() {
    let x: u64 = any();
    let held: [u8; MAX_HELD_BYTES] = any();
    for n in 0..=MAX_HELD_BYTES {
        u64_round_trips_after(x, &held[..n]);
    }
}

/// [`every_u64_round_trips`] for one buffer that already holds `held`.
fn u64_round_trips_after(x: u64, held: &[u8]) {
    let mut buf = held.to_vec();
    push_u64_varint(&mut buf, x);
    assert_eq!(buf[..held.len()], held[..]);
    let enc = &buf[held.len()..];
    let len = enc.len();
    let bits = (u64::BITS - x.leading_zeros()) as usize;
    assert_eq!(len, bits.div_ceil(BITS_PER_BYTE).max(1));
    assert_eq!(reference_decode(enc), Some((x, len)));
    let cut = any_where(|&k: &usize| k < len);
    assert_eq!(decode(&enc[..cut]), None);
    buf.push(any());
    let mut at = held.len();
    assert_eq!(read_u64_varint(&buf, &mut at), Some(x));
    assert_eq!(at, held.len() + len);
}

/// Every `u32` takes [`varint_len`] bytes, leaves the bytes before it
/// alone, and reads back through `read_varint`.
#[kani::proof]
#[kani::unwind(12)]
fn every_u32_round_trips_in_its_length() {
    let v: u32 = any();
    let held: [u8; MAX_HELD_BYTES] = any();
    for n in 0..=MAX_HELD_BYTES {
        let mut buf = held[..n].to_vec();
        push_varint(&mut buf, v);
        assert_eq!(buf[..n], held[..n]);
        assert_eq!(buf.len(), n + varint_len(v));
        let mut at = n;
        assert_eq!(read_varint(&buf, &mut at), Some(v));
        assert_eq!(at, buf.len());
    }
}

/// Any string of up to eleven bytes decodes exactly as the definition
/// says. A string that stops before its last byte, takes more than ten
/// bytes, or overflows 64 bits is refused. A value is returned only with
/// the position just past its last byte.
#[kani::proof]
#[kani::unwind(12)]
fn decode_matches_the_definition() {
    let bytes: [u8; DECODE_BYTES] = any();
    let len = any_where(|&n: &usize| n <= DECODE_BYTES);
    assert_eq!(decode(&bytes[..len]), reference_decode(&bytes[..len]));
}

/// A twelfth byte never changes what the first eleven decode to.
#[kani::proof]
#[kani::unwind(13)]
fn decode_stops_by_its_eleventh_byte() {
    let bytes: [u8; DECODE_BYTES + 1] = any();
    assert_eq!(decode(&bytes), decode(&bytes[..DECODE_BYTES]));
}

/// Decoding from any position reads what decoding the bytes from there on
/// would. A position past the end is refused, and the position is left
/// where it was.
#[kani::proof]
#[kani::unwind(12)]
fn decode_reads_from_its_start() {
    let bytes: [u8; DECODE_BYTES] = any();
    let len = any_where(|&n: &usize| n <= DECODE_BYTES);
    let start: usize = any();
    let mut at = start;
    let got = read_u64_varint(&bytes[..len], &mut at);
    if start > len {
        assert_eq!(got, None);
        assert_eq!(at, start);
    } else {
        let expected = decode(&bytes[start..len]);
        assert_eq!(got.map(|v| (v, at - start)), expected);
    }
}

/// `read_varint`'s one-byte fast path returns what the general decoder
/// would, refusing what does not fit a `u32`, and moves the position
/// just as far.
#[kani::proof]
#[kani::unwind(12)]
fn read_varint_agrees_with_the_general_decoder() {
    let bytes: [u8; DECODE_BYTES] = any();
    let len = any_where(|&n: &usize| n <= DECODE_BYTES);
    let start: usize = any();
    let (mut fast_at, mut general_at) = (start, start);
    let fast = read_varint(&bytes[..len], &mut fast_at);
    let general =
        read_u64_varint(&bytes[..len], &mut general_at).and_then(|v| u32::try_from(v).ok());
    assert_eq!(fast, general);
    assert_eq!(fast_at, general_at);
}
