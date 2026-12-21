// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Bounded proofs, checked by Kani (`make kani`), that every reader of a
//! bit-packed stream returns exactly the bits the stream holds, and that
//! every writer puts them there.
//!
//! A unit test tries the widths and lengths someone thought of; a lane that
//! spills into a ninth byte only at widths 58 to 63, or a fast loop that
//! stops one lane early near the payload's end, hides between them. Kani
//! instead checks every payload byte value, every start lane and every run
//! length up to the bounds below, and reports any input where a reader
//! disagrees with [`reference`], indexes out of bounds, overflows or panics.
//!
//! Each width is its own proof (module `w<width>`): a fixed width keeps the
//! solver's problem small, and every width from 0 to 64 is still checked.
//! Each proof's payload is sized for its width, so a run from any of the
//! start lanes fits and every bit offset within a byte occurs.
//! The bounds are chosen so each proof reaches every code path the reader
//! has: the 8-byte fast load, the ninth-byte spill, the zero-padded tail,
//! and, at every `u32` width, whole groups of eight lanes: one before a
//! fast or padded lane in [`unpack_lanes_u32`], and two in a row in its
//! group loop. The AVX2 kernel is
//! outside Kani's reach (it does not model x86 intrinsics), so these proofs
//! cover the scalar path the kernel is tested against bit for bit.

use kani::{any, any_where, assume};

use crate::superfile::bits::{
    LANE_GROUP, for_each_lane, get_bits, low_mask, pack_lanes_u32, payload_bytes, put_bits,
    unpack_groups, unpack_lanes_u32,
};

// The pack proofs stop after one flush on the strength of a debug assertion
// in `pack_lanes_u32`; without debug assertions it would go unchecked.
#[cfg(not(debug_assertions))]
compile_error!("the Kani proofs need debug assertions: run them without --release");

/// Start lanes a proof ranges over. A reader's paths depend on
/// where a run starts only through the bit offset `from·width mod 8` and
/// how far the run is from the payload's end; starts `0..8` give every
/// offset a width can have (the multiples of `gcd(width, 8)`), and the
/// payload length, left free, gives every distance to the end.
const START_LANES: usize = 8;

/// Lanes a `u64` run proof reads or writes after its start: a fast lane, a
/// spill and a tail fit in one run.
const U64_RUN_LANES: usize = 3;

/// Lanes an unpack proof reads after its start: one whole group of eight,
/// then one lane, which the payload's length sends to the fast loop or the
/// padded tail. Runs of up to eight lanes cover the fast loop followed by
/// the tail without a group.
const U32_RUN_LANES: usize = 9;

/// Lanes a group-unpack proof reads: two whole groups, so the group loop
/// moves from one group to the next. That move is the loop's only state
/// (the byte the group starts at), so a third group repeats the second.
const GROUP_RUN_LANES: usize = 2 * LANE_GROUP;

/// Bytes a lane can span: 64 bits starting at bit 7 of a byte end in the
/// ninth.
const LANE_SPAN_BYTES: usize = 9;

/// Bits [`pack_lanes_u32`] gathers before it writes a word.
const WORD_BITS: usize = u32::BITS as usize;

/// Bit `pos` of a little-endian bit stream.
fn bit_at(bytes: &[u8], pos: usize) -> u64 {
    u64::from((bytes[pos / 8] >> (pos % 8)) & 1)
}

/// The `width` bits from bit `shift` of `bytes`, read one bit at a time:
/// the definition of a little-endian bit stream.
fn bits_one_at_a_time(bytes: &[u8], shift: usize, width: u8) -> u64 {
    let mut v = 0;
    for k in 0..usize::from(width) {
        v |= bit_at(bytes, shift + k) << k;
    }
    v
}

/// The `width` bits from bit `shift` of `bytes` (`shift < 8`), read as one
/// window of the first [`LANE_SPAN_BYTES`] bytes. The same value as
/// [`bits_one_at_a_time`] (proved per width below), but a few byte reads
/// instead of one per bit, which keeps the run proofs small.
fn bits_by_window(bytes: &[u8], shift: usize, width: u8) -> u64 {
    let mut window = 0u128;
    for (k, &b) in bytes.iter().take(LANE_SPAN_BYTES).enumerate() {
        window |= u128::from(b) << (8 * k);
    }
    let mask = (1u128 << width) - 1;
    ((window >> shift) & mask) as u64
}

/// Value `i` of a `width`-bit stream, `None` when it ends past the payload:
/// the value every reader must return.
fn reference(payload: &[u8], i: usize, width: u8) -> Option<u64> {
    let start = i * usize::from(width);
    if (start + usize::from(width)).div_ceil(8) > payload.len() {
        return None;
    }
    Some(bits_by_window(&payload[start / 8..], start % 8, width))
}

/// Whether every bit from bit `end` on is clear in `buf`, which holds
/// exactly `end.div_ceil(8)` bytes: the padding a writer must leave zero.
fn padding_is_clear(buf: &[u8], end: usize) -> bool {
    end % 8 == 0 || buf[end / 8] >> (end % 8) == 0
}

/// Whether a run of lanes `from..from + n` at `width` bits ends inside a
/// payload of `len` bytes.
fn run_fits(len: usize, from: usize, n: usize, width: u8) -> bool {
    ((from + n) * usize::from(width)).div_ceil(8) <= len
}

fn check_window_is_bit_definition(width: u8) {
    let bytes: [u8; LANE_SPAN_BYTES] = any();
    let len = any_where(|&n: &usize| n <= LANE_SPAN_BYTES);
    let shift = any_where(|&s: &usize| s < 8);
    assume((shift + usize::from(width)).div_ceil(8) <= len);
    let lane = &bytes[..len];
    assert_eq!(
        bits_by_window(lane, shift, width),
        bits_one_at_a_time(lane, shift, width)
    );
}

/// Bytes a reader can touch in runs of up to `run` lanes from any start:
/// up to the last lane's 8-byte load and the ninth byte it may spill into.
/// A longer payload sends every lane down the same path and reads the same
/// bytes, so a proof over payloads up to this length covers every length.
const fn reach_bytes(width: u8, run: usize) -> usize {
    (START_LANES - 1 + run - 1) * width as usize / 8 + LANE_SPAN_BYTES
}

/// Lanes a pack proof writes at `width`: enough to flush a 32-bit word and
/// leave a partial one, so every flush and the final short chunk are
/// reached.
///
/// A width that does not divide 32 leaves a remainder in the accumulator
/// after a flush, so the proof flushes twice to start a word from a carried
/// remainder too. That reaches two of the possible remainders, not all of
/// them (3 and 1 of 1..=4 at width 5); the loop treats every remainder the
/// same way, one shift by it and one compare against 32. A width that
/// divides 32 empties the accumulator at every
/// flush (`pack_lanes_u32` asserts it, and Kani checks that assertion), so
/// the state after a flush is the state a fresh call starts from: a longer
/// run is one full word followed by a shorter run, which the proof already
/// covers. One flush is then enough, which halves the lanes at the narrow
/// widths, where the lanes are most numerous. Width 0 writes nothing, and
/// two lanes show it.
const fn pack_lanes(width: u8) -> usize {
    match width as usize {
        0 => 2,
        w if WORD_BITS % w == 0 => WORD_BITS / w + 1,
        w => 2 * WORD_BITS / w + 2,
    }
}

/// Bytes [`pack_lanes`] lanes take at `width`: [`payload_bytes`], usable
/// where a constant is needed.
const fn pack_payload_bytes(width: u8) -> usize {
    (pack_lanes(width) * width as usize).div_ceil(8)
}

fn check_get_bits<const PAYLOAD: usize>(width: u8) {
    let bytes: [u8; PAYLOAD] = any();
    let len = any_where(|&n: &usize| n <= PAYLOAD);
    let i = any_where(|&i: &usize| i < START_LANES);
    let payload = &bytes[..len];
    assert_eq!(get_bits(payload, i, width), reference(payload, i, width));
}

fn check_for_each_lane<const PAYLOAD: usize>(width: u8) {
    let bytes: [u8; PAYLOAD] = any();
    let len = any_where(|&n: &usize| n <= PAYLOAD);
    let from = any_where(|&f: &usize| f < START_LANES);
    let n = any_where(|&n: &usize| n <= U64_RUN_LANES);
    let payload = &bytes[..len];
    let mut seen = 0;
    let read = for_each_lane(payload, from, n, width, |v| {
        assert_eq!(Some(v), reference(payload, from + seen, width));
        seen += 1;
    });
    let fits = width == 0 || run_fits(len, from, n, width);
    assert_eq!(read.is_some(), fits);
    assert_eq!(seen, if fits { n } else { 0 });
}

fn check_put_bits<const PAYLOAD: usize>(width: u8) {
    let values: [u64; U64_RUN_LANES] = any();
    let from = any_where(|&f: &usize| f < START_LANES);
    let n = any_where(|&n: &usize| n <= U64_RUN_LANES);
    let mut bytes = [0u8; PAYLOAD];
    let buf = &mut bytes[..payload_bytes(from + n, width)];
    for (k, &v) in values[..n].iter().enumerate() {
        let bit = (from + k) * usize::from(width);
        put_bits(buf, bit, v & low_mask(width), width);
    }
    for (k, &v) in values[..n].iter().enumerate() {
        assert_eq!(reference(buf, from + k, width), Some(v & low_mask(width)));
    }
    for j in 0..from {
        assert_eq!(reference(buf, j, width), Some(0));
    }
    assert!(padding_is_clear(buf, (from + n) * usize::from(width)));
}

fn check_unpack_lanes_u32<const PAYLOAD: usize>(width: u8) {
    let bytes: [u8; PAYLOAD] = any();
    let len = any_where(|&n: &usize| n <= PAYLOAD);
    let from = any_where(|&f: &usize| f < START_LANES);
    let n = any_where(|&n: &usize| n <= U32_RUN_LANES);
    let payload = &bytes[..len];
    // Callers reuse `out` without clearing it, so it starts as anything.
    let mut out: [u32; U32_RUN_LANES] = any();
    let read = unpack_lanes_u32(payload, from, width, &mut out[..n]);
    let fits = width == 0 || run_fits(len, from, n, width);
    assert_eq!(read.is_some(), fits);
    if fits {
        for (k, &v) in out[..n].iter().enumerate() {
            assert_eq!(Some(u64::from(v)), reference(payload, from + k, width));
        }
    }
}

fn check_pack_lanes_u32<const LANES: usize, const PAYLOAD: usize>(width: u8) {
    let lanes: [u32; LANES] = any();
    let n = any_where(|&n: &usize| n <= LANES);
    // Packing writes over the whole buffer, so it may start as anything.
    let mut bytes: [u8; PAYLOAD] = any();
    let buf = &mut bytes[..payload_bytes(n, width)];
    pack_lanes_u32(buf, &lanes[..n], width);
    for (k, &lane) in lanes[..n].iter().enumerate() {
        assert_eq!(
            reference(buf, k, width),
            Some(u64::from(lane) & low_mask(width))
        );
    }
    assert!(padding_is_clear(buf, n * usize::from(width)));
}

fn check_unpack_groups<const PAYLOAD: usize>(width: u8) {
    // Width 0 never reaches the groups: `unpack_lanes_u32` fills zeros first.
    if width == 0 {
        return;
    }
    let payload: [u8; PAYLOAD] = any();
    let from = any_where(|&f: &usize| f < START_LANES);
    let mut out: [u32; GROUP_RUN_LANES] = any();
    unpack_groups(&payload, from * usize::from(width), width, &mut out);
    for (k, &v) in out.iter().enumerate() {
        assert_eq!(Some(u64::from(v)), reference(&payload, from + k, width));
    }
}

/// The `u64` proofs for each listed width; the `u32` ones too for widths
/// given a pack unwind limit.
///
/// Each unwind limit is above the longest loop the proof runs, with a step
/// to spare: a limit too low fails the proof with an unwinding assertion
/// rather than passing it. Kani unrolls a loop whose trip count is a free
/// value to the full limit, whatever bound is assumed on it, so a loose
/// limit makes a proof slow. The longest loops: the 9-byte lane window, the
/// [`U32_RUN_LANES`] lanes of an unpack, the [`GROUP_RUN_LANES`] lanes of a
/// group unpack, and the [`pack_lanes`] lanes of a pack, which is why that
/// limit is listed per width.
macro_rules! width_proofs {
    (@u32 $width:literal) => {};
    (@u32 $width:literal $pack_unwind:literal) => {
        #[kani::proof]
        #[kani::unwind(11)]
        fn unpack_lanes_u32() {
            check_unpack_lanes_u32::<{ reach_bytes($width, U32_RUN_LANES) }>($width);
        }

        #[kani::proof]
        #[kani::unwind(17)]
        fn unpack_groups() {
            check_unpack_groups::<{ reach_bytes($width, GROUP_RUN_LANES) }>($width);
        }

        #[kani::proof]
        #[kani::unwind($pack_unwind)]
        fn pack_lanes_u32() {
            check_pack_lanes_u32::<{ pack_lanes($width) }, { pack_payload_bytes($width) }>(
                $width,
            );
        }
    };
    ($($module:ident = $width:literal $(pack $pack_unwind:literal)?),* $(,)?) => {$(
        mod $module {
            use crate::superfile::bits::proofs::*;

            #[kani::proof]
            #[kani::unwind(65)]
            fn reference() {
                check_window_is_bit_definition($width);
            }

            #[kani::proof]
            #[kani::unwind(10)]
            fn get_bits() {
                check_get_bits::<{ reach_bytes($width, 1) }>($width);
            }

            #[kani::proof]
            #[kani::unwind(10)]
            fn for_each_lane() {
                check_for_each_lane::<{ reach_bytes($width, U64_RUN_LANES) }>($width);
            }

            #[kani::proof]
            #[kani::unwind(10)]
            fn put_bits() {
                check_put_bits::<{ reach_bytes($width, U64_RUN_LANES) }>($width);
            }

            width_proofs!(@u32 $width $($pack_unwind)?);
        }
    )*};
}

width_proofs!(
    w0 = 0 pack 10, w1 = 1 pack 35, w2 = 2 pack 19, w3 = 3 pack 25, w4 = 4 pack 11,
    w5 = 5 pack 16, w6 = 6 pack 14, w7 = 7 pack 13, w8 = 8 pack 10, w9 = 9 pack 11,
    w10 = 10 pack 10, w11 = 11 pack 10, w12 = 12 pack 10, w13 = 13 pack 10, w14 = 14 pack 10,
    w15 = 15 pack 10, w16 = 16 pack 10, w17 = 17 pack 10, w18 = 18 pack 10, w19 = 19 pack 10,
    w20 = 20 pack 10, w21 = 21 pack 10, w22 = 22 pack 10, w23 = 23 pack 10, w24 = 24 pack 10,
    w25 = 25 pack 10, w26 = 26 pack 10, w27 = 27 pack 10, w28 = 28 pack 10, w29 = 29 pack 10,
    w30 = 30 pack 10, w31 = 31 pack 10, w32 = 32 pack 10, w33 = 33, w34 = 34, w35 = 35, w36 = 36,
    w37 = 37, w38 = 38, w39 = 39, w40 = 40, w41 = 41, w42 = 42, w43 = 43, w44 = 44, w45 = 45,
    w46 = 46, w47 = 47, w48 = 48, w49 = 49, w50 = 50, w51 = 51, w52 = 52, w53 = 53, w54 = 54,
    w55 = 55, w56 = 56, w57 = 57, w58 = 58, w59 = 59, w60 = 60, w61 = 61, w62 = 62, w63 = 63,
    w64 = 64,
);
