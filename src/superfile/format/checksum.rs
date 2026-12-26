// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! CRC32C wrapper.
//!
//! Every section of every blob ends with a 4-byte CRC32C of its body —
//! the format-spec invariant. This module is a thin shim over the
//! `crc-fast` crate (CLMUL-based, folds multiple streams in vector
//! registers on x86_64 and aarch64) so the rest of the codebase has
//! a single, named entry point and so we can swap implementations
//! without touching call sites.
//!
//! Earlier revisions used the `crc32c` crate, which dispatches to
//! the scalar SSE4.2 `_mm_crc32_u64` instruction. That is fast, but
//! bottlenecked by one dependency chain. The CLMUL path breaks that
//! chain by folding over parallel streams, which matters on the
//! 1.5 GiB vector cold-open path.
//!
//! Use the Castagnoli polynomial (0x1EDC6F41) — the same one used
//! by iSCSI, Btrfs, Parquet bloom filters, and most modern systems.
//! `crc-fast` exposes this as `CrcAlgorithm::Crc32Iscsi` /
//! `crc32_iscsi(...)`.

use crc_fast::{CrcAlgorithm, Digest, checksum_combine};

/// Compute CRC32C over `bytes`. Hardware-accelerated when the crate's
/// runtime feature detection finds SSE4.2 (x86) or v8.1 CRC (ARM); falls
/// back to a software implementation otherwise.
#[inline]
pub fn crc32c(bytes: &[u8]) -> u32 {
    crc_fast::crc32_iscsi(bytes) as u32
}

/// Streaming variant — extend a prior `prev` CRC by `bytes`. Used by
/// streaming builders and kept here so callers don't reach for the
/// upstream crate directly.
///
/// CRC32C's finished value is its register with every bit flipped, so the
/// register `prev` left off at is `!prev`, and resuming from it costs only
/// the bytes. Combining a separate CRC of `bytes` into `prev` gives the same
/// value but pays a polynomial combine per call, which dominated writing an
/// index of many short terms.
#[inline]
pub fn crc32c_append(prev: u32, bytes: &[u8]) -> u32 {
    let mut digest = Digest::new_with_init_state(CrcAlgorithm::Crc32Iscsi, u64::from(!prev));
    digest.update(bytes);
    digest.finalize() as u32
}

/// CRC32C of two byte runs joined, from the CRC of each and the length of the
/// second.
#[inline]
pub fn crc32c_combine(first: u32, second: u32, second_len: u64) -> u32 {
    checksum_combine(
        CrcAlgorithm::Crc32Iscsi,
        u64::from(first),
        u64::from(second),
        second_len,
    ) as u32
}

#[cfg(test)]
mod tests {
    use std::iter::repeat_n;

    use super::*;

    // Castagnoli reference vectors. These match RFC 3720 / iSCSI test data
    // and the published `crc32c` crate test fixtures.

    #[test]
    fn empty_input_is_zero() {
        // crc32c() of empty input is 0 by definition.
        assert_eq!(crc32c(b""), 0);
    }

    #[test]
    fn single_byte_known_vector() {
        // crc32c("a") = 0xC1D04330 (standard Castagnoli reference).
        assert_eq!(crc32c(b"a"), 0xC1D0_4330);
    }

    #[test]
    fn ascii_string_known_vector() {
        // crc32c("123456789") = 0xE3069283 — the classic CRC reference vector.
        assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    }

    #[test]
    fn append_matches_one_shot() {
        // Streaming over arbitrary chunks must agree with a single-shot call.
        let bytes: &[u8] = b"the quick brown fox jumps over the lazy dog";
        let one_shot = crc32c(bytes);

        let mut acc = 0u32;
        for chunk in bytes.chunks(7) {
            acc = crc32c_append(acc, chunk);
        }
        assert_eq!(acc, one_shot);

        // Single-byte chunks too — most pathological case.
        let mut acc2 = 0u32;
        for chunk in bytes.chunks(1) {
            acc2 = crc32c_append(acc2, chunk);
        }
        assert_eq!(acc2, one_shot);
    }

    #[test]
    fn append_matches_combining_a_separate_crc() {
        // What `crc32c_append` computed before resuming the register: a CRC
        // of the suffix combined into the prefix's. Every split of a buffer,
        // across lengths that cross the crate's small-input and folding paths.
        let combine =
            |prev: u32, bytes: &[u8]| crc32c_combine(prev, crc32c(bytes), bytes.len() as u64);
        let buf: Vec<u8> = (0..4096u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        for len in [0, 1, 2, 3, 7, 8, 15, 16, 31, 63, 64, 255, 256, 1000, 4096] {
            let data = &buf[..len];
            for cut in 0..=len.min(70) {
                let prev = crc32c(&data[..cut]);
                assert_eq!(
                    crc32c_append(prev, &data[cut..]),
                    combine(prev, &data[cut..]),
                    "len {len} cut {cut}"
                );
                assert_eq!(
                    crc32c_append(prev, &data[cut..]),
                    crc32c(data),
                    "len {len} cut {cut}"
                );
            }
        }
    }

    #[test]
    fn append_with_zero_seed_equals_one_shot() {
        // crc32c_append(0, x) === crc32c(x). Documents the "fresh stream
        // starts at 0" invariant for callers.
        assert_eq!(crc32c_append(0, b"hello"), crc32c(b"hello"));
    }

    #[test]
    fn alignment_does_not_affect_result() {
        // Hardware CRC instructions can be alignment-sensitive on some
        // microarchitectures; the crate's wrapper handles that. Verify
        // shifted slices give identical results.
        let buf: Vec<u8> = (0..1024u16).map(|i| i as u8).collect();
        let baseline = crc32c(&buf);
        for shift in 1..16 {
            let shifted: Vec<u8> = repeat_n(0u8, shift).chain(buf.iter().copied()).collect();
            assert_eq!(crc32c(&shifted[shift..]), baseline);
        }
    }

    #[test]
    fn different_inputs_give_different_outputs() {
        // Sanity: changing one bit changes the CRC. This is the whole
        // point of using a CRC vs nothing.
        let a = crc32c(b"AAAA");
        let b = crc32c(b"AAAB");
        assert_ne!(a, b);
    }

    #[test]
    fn large_input_does_not_panic_or_truncate() {
        // 4 MB input — exercise the streaming path inside the crate.
        let big: Vec<u8> = (0..4_000_000).map(|i| (i % 256) as u8).collect();
        let _ = crc32c(&big);
    }
}
