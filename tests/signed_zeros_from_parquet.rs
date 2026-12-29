// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors
//! Limited orders over both float zeros, read from Parquet. Its own binary,
//! because the decoded-column cache is sized once per process.
#![deny(clippy::unwrap_used)]

mod signed_zeros;

#[test]
fn a_limit_over_both_zeros_reads_parquet() {
    signed_zeros::a_limit_keeps_the_first_rows(0);
}
