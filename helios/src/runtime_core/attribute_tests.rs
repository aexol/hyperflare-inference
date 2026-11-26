/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

/// A 64-byte kernel-node attribute value with `words` in its leading 8-byte fields.
fn value(words: &[u64]) -> [u64; 8] {
    let mut raw = [0u64; 8];
    raw[..words.len()].copy_from_slice(words);
    raw
}

#[test]
fn matching_attribute_of_id_1_8_or_10_skips_the_write() {
    for id in [1, 8, 10] {
        assert!(!attribute_write_required(
            id,
            &value(&[0, 0, 0]),
            &value(&[0, 0, 0]),
            true
        ));
    }
}

#[test]
fn matching_zero_restriction_attribute_skips_the_write() {
    assert!(!attribute_write_required(
        11,
        &value(&[0, 0, 0]),
        &value(&[0, 0, 0]),
        true
    ));
}

#[test]
fn matching_access_policy_attribute_skips_the_write() {
    assert!(!attribute_write_required(
        9,
        &value(&[0, 1]),
        &value(&[0, 1]),
        true
    ));
}

#[test]
fn differing_access_policy_attribute_requires_the_write() {
    assert!(attribute_write_required(
        9,
        &value(&[0, 1]),
        &value(&[0, 0]),
        true
    ));
}

#[test]
fn differing_restriction_attribute_requires_the_write() {
    assert!(attribute_write_required(
        11,
        &value(&[4, 1, 1]),
        &value(&[0, 0, 0]),
        true
    ));
}

#[test]
fn relocated_attribute_requires_the_write() {
    let stored = value(&[0x7fff_0000_0000, 0x40]);
    assert!(attribute_write_required(1, &stored, &stored, false));
}

#[test]
fn cooperative_attribute_requires_the_write() {
    let stored = value(&[1, 0, 0]);
    assert!(attribute_write_required(2, &stored, &stored, true));
}
