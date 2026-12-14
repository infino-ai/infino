// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Proofs, checked by Kani (`make kani`), that the range index's keys sort
//! exactly as their values do, over every value of each type.
//!
//! A range query turns its bounds into keys and reads the rows whose keys
//! fall between them. If one pair of values sorted one way and their keys
//! the other, a query would silently skip a matching row or return one
//! that does not match. The keys have no loops, so each proof covers its
//! whole domain: every pair of `i64`, every pair of `u64`, and every pair
//! of `f64` bit patterns, NaNs and both zeros included.

use std::cmp::Ordering;

use kani::any;

use crate::superfile::range::{float_key, signed_key, unsigned_key};

/// Signed keys sort as the `i64`s do.
#[kani::proof]
fn signed_keys_sort_as_their_values() {
    let (a, b): (i64, i64) = (any(), any());
    assert_eq!(signed_key(a).cmp(&signed_key(b)), a.cmp(&b));
}

/// Unsigned keys sort as the `u64`s do.
#[kani::proof]
fn unsigned_keys_sort_as_their_values() {
    let (a, b): (u64, u64) = (any(), any());
    assert_eq!(unsigned_key(a).cmp(&unsigned_key(b)), a.cmp(&b));
}

/// Float keys sort in the IEEE total order, the order Arrow's comparison
/// kernels evaluate a predicate in. Two keys are equal only for the same
/// bit pattern, since the total order is.
#[kani::proof]
fn float_keys_sort_in_the_total_order() {
    let (a, b): (f64, f64) = (any(), any());
    assert_eq!(float_key(a).cmp(&float_key(b)), a.total_cmp(&b));
}

/// Float keys follow `float_key`'s documented order, `-NaN < -inf < … <
/// -0.0 < 0.0 < … < inf < NaN`, checked against `<` rather than bits.
#[kani::proof]
fn float_keys_follow_the_documented_order() {
    let (a, b): (f64, f64) = (any(), any());
    let expected = match (a.is_nan(), b.is_nan()) {
        (false, false) => match a.partial_cmp(&b) {
            Some(Ordering::Equal) => a.is_sign_positive().cmp(&b.is_sign_positive()),
            Some(order) => order,
            None => unreachable!("neither value is NaN"),
        },
        (true, false) => match a.is_sign_negative() {
            true => Ordering::Less,
            false => Ordering::Greater,
        },
        (false, true) => match b.is_sign_negative() {
            true => Ordering::Greater,
            false => Ordering::Less,
        },
        (true, true) => return,
    };
    assert_eq!(float_key(a).cmp(&float_key(b)), expected);
}
