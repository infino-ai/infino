// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Full-text search subsystem — the BM25 + posting list + term dictionary
//! stack lives here.

pub mod analysis;
pub mod bm25;
pub mod builder;
pub(crate) mod fuzzy_term;
pub(crate) mod fuzzy_word;
pub mod json_path;
pub(crate) mod list_terms;
pub(crate) mod positions;
pub mod posting;
pub mod reader;
pub(crate) mod reorder;
pub(crate) mod short;
pub(crate) mod sorted_merge;
pub(crate) mod term_table;
pub mod tokenize;
pub(crate) mod word_pattern;
