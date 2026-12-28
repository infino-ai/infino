// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! Limited orders over both float zeros, read from kept decoded columns. Its
//! own binary, because the decoded-column cache is sized once per process.
#![deny(clippy::unwrap_used)]

mod signed_zeros;

/// Bytes of decoded columns kept: more than the tables hold.
const KEPT_BYTES: u64 = 64 * 1024 * 1024;

#[test]
fn a_limit_over_both_zeros_reads_kept_columns() {
    signed_zeros::a_limit_keeps_the_first_rows(KEPT_BYTES);
}
