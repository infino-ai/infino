// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! Split FixedSizeList vector columns out of an input `RecordBatch`.
//!
//! Supertable's append API takes a single `RecordBatch` carrying
//! both scalar columns and vector columns. The underlying
//! `SuperfileBuilder::add_batch` expects vectors out of band as
//! `&[&[f32]]`. `split_vectors` is the bridge.
//!
//! ## What gets validated at split time
//!
//! The batch has already been brought to the table's shape by the
//! schema resolver; the checks here are the ones that depend on the
//! vector data of a specific `RecordBatch`: every declared vector
//! column is present as a `FixedSizeList<Float32>` of the declared
//! dimension, and every vector present has every lane. A null vector is a
//! row with no vector: it keeps its row and gets no posting, so the split
//! hands back each column's null buffer beside its values.
//!
//! ## Zero-copy
//!
//! The returned `&[f32]` slices view directly into the input
//! batch's `Float32Array` buffers. No copy at split time. Lifetime:
//! tied to `&'a RecordBatch`, so callers must keep the batch alive
//! while using the slices. The writer side buffers
//! `Arc<Float32Array>` directly to extend the lifetime past a
//! single `append` call.

use arrow::buffer::NullBuffer;
use arrow_array::{Array, FixedSizeListArray, Float32Array, RecordBatch};

use crate::supertable::{error::BuildError, manifest::ManifestSnapshot};

/// Maximum number of null row offsets collected into a
/// `VectorColumnHasNulls` error. Bounds the error payload so a batch
/// that is null-heavy doesn't produce an unbounded diagnostic list.
const MAX_NULL_OFFSETS_IN_ERROR: usize = 5;

/// A batch split into its scalar columns and its vector columns.
#[derive(Debug)]
pub(crate) struct SplitBatch<'a> {
    /// The non-vector columns, in the batch's order.
    pub scalar: RecordBatch,
    /// One flat slice per declared vector column, in declaration order,
    /// with a slot for every row (a null row's slot is never read).
    pub vectors: Vec<&'a [f32]>,
    /// Per vector column, which rows hold a vector; `None` when all do.
    pub nulls: Vec<Option<NullBuffer>>,
}

impl SplitBatch<'_> {
    /// The vector values of the rows that hold a vector, over every vector
    /// column: what a write is metered for. A null row's slot is filler and
    /// is not counted.
    pub fn present_vector_elems(&self) -> usize {
        let rows = self.scalar.num_rows();
        if rows == 0 {
            return 0;
        }
        self.vectors
            .iter()
            .zip(&self.nulls)
            .map(|(values, nulls)| {
                let dim = values.len() / rows;
                dim * (rows - nulls.as_ref().map_or(0, NullBuffer::null_count))
            })
            .sum()
    }
}

/// Split vector columns out of `batch`.
///
/// See module docs for what's validated here vs at options time.
pub(crate) fn split_vectors<'a>(
    batch: &'a RecordBatch,
    manifest: &ManifestSnapshot,
) -> Result<SplitBatch<'a>, BuildError> {
    // 1. Pull each vector column out, validate FixedSizeList shape and
    //    whole vectors, view the inner Float32Array as &[f32].
    let configs = manifest.vector_configs();
    let mut vectors: Vec<&'a [f32]> = Vec::with_capacity(configs.len());
    let mut nulls: Vec<Option<NullBuffer>> = Vec::with_capacity(configs.len());
    for vc in &configs {
        let idx =
            batch
                .schema()
                .index_of(&vc.column)
                .map_err(|_| BuildError::VectorColumnMissing {
                    column: vc.column.clone(),
                })?;
        let col = batch.column(idx);

        let fsl = col
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .ok_or_else(|| BuildError::VectorColumnNotFixedSizeList {
                column: vc.column.clone(),
                dim: vc.dim,
                actual: format!("{:?}", col.data_type()),
            })?;

        // The FixedSizeListArray's list_size must match dim.
        // (Options-time validation already checked this against the
        // schema, but a freshly constructed RecordBatch with a
        // schema arg whose FixedSizeList is mis-sized would slip
        // through — defensive check.)
        let list_size = usize::try_from(fsl.value_length()).unwrap_or(usize::MAX);
        if list_size != vc.dim {
            return Err(BuildError::VectorColumnDimMismatch {
                column: vc.column.clone(),
                expected: vc.dim,
                actual: list_size,
            });
        }

        // A null vector is a row without one; keep which rows they are.
        let row_nulls = fsl.logical_nulls().filter(|n| n.null_count() > 0);

        // Inner Float32Array. The FixedSizeList's flat values array
        // is exactly `n_rows * list_size` long; we view it as &[f32].
        let inner = fsl
            .values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .ok_or_else(|| BuildError::VectorColumnNotFixedSizeList {
                column: vc.column.clone(),
                dim: vc.dim,
                actual: format!("{:?}", col.data_type()),
            })?;

        // Refuse a null lane inside a vector that is present: a vector
        // with a missing lane has no place in the index. The lanes of a
        // null row are its slot's filler and are never read.
        if inner.null_count() > 0 {
            let first_nulls = collect_first_null_lanes(
                inner,
                list_size,
                row_nulls.as_ref(),
                MAX_NULL_OFFSETS_IN_ERROR,
            );
            if !first_nulls.is_empty() {
                return Err(BuildError::VectorColumnHasNulls {
                    column: vc.column.clone(),
                    first_nulls,
                });
            }
        }

        vectors.push(inner.values());
        nulls.push(row_nulls);
    }

    // 2. The scalar batch: every column that is not a vector column, in
    //    the batch's order.
    let scalar_indices: Vec<usize> = batch
        .schema()
        .fields()
        .iter()
        .enumerate()
        .filter(|(_, f)| !configs.iter().any(|vc| vc.column == *f.name()))
        .map(|(i, _)| i)
        .collect();
    let scalar_batch = batch
        .project(&scalar_indices)
        .expect("indices were enumerated from this batch's schema");

    Ok(SplitBatch {
        scalar: scalar_batch,
        vectors,
        nulls,
    })
}

/// The first `max` lane offsets that are null inside a vector that is
/// present (its row is not null in `row_nulls`).
fn collect_first_null_lanes(
    arr: &Float32Array,
    dim: usize,
    row_nulls: Option<&NullBuffer>,
    max: usize,
) -> Vec<usize> {
    let mut out = Vec::with_capacity(max);
    for i in 0..arr.len() {
        let row_present = row_nulls.is_none_or(|n| n.is_valid(i / dim.max(1)));
        if row_present && arr.is_null(i) {
            out.push(i);
            if out.len() >= max {
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{Array, Float32Array, LargeStringArray, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};

    use super::*;
    use crate::{
        superfile::{
            builder::{FtsConfig, VectorConfig},
            vector::{distance::Metric, rerank_codec::RerankCodec},
        },
        supertable::options::SupertableOptions,
    };

    fn fixed_list_f32(dim: usize) -> DataType {
        DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            dim as i32,
        )
    }

    fn snapshot(options: SupertableOptions) -> ManifestSnapshot {
        ManifestSnapshot::empty(Arc::new(options))
    }

    fn schema_id_title_emb(dim: usize) -> Arc<Schema> {
        Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("emb", fixed_list_f32(dim), false),
        ]))
    }

    fn vc(name: &str, dim: usize) -> VectorConfig {
        VectorConfig {
            column: name.into(),
            dim,
            rot_seed: 0,
            metric: Metric::Cosine,
            rerank_codec: RerankCodec::Fp32,
            provided_centroids: None,
        }
    }

    fn fc(name: &str) -> FtsConfig {
        FtsConfig::new(name)
    }

    /// Build a FixedSizeListArray of `n_rows` × `dim` f32s from a flat
    /// `Vec<f32>` of length `n_rows * dim`. No null entries.
    fn build_fsl(flat: Vec<f32>, dim: usize) -> FixedSizeListArray {
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let values = Float32Array::from(flat);
        FixedSizeListArray::try_new(item_field, dim as i32, Arc::new(values), None)
            .expect("build FixedSizeListArray")
    }

    fn build_batch(schema: Arc<Schema>, n: usize, dim: usize) -> RecordBatch {
        let titles = LargeStringArray::from((0..n).map(|i| format!("doc {i}")).collect::<Vec<_>>());
        let mut flat = Vec::with_capacity(n * dim);
        for i in 0..n {
            for j in 0..dim {
                flat.push((i * dim + j) as f32);
            }
        }
        let fsl = build_fsl(flat, dim);
        RecordBatch::try_new(schema, vec![Arc::new(titles), Arc::new(fsl)])
            .expect("build RecordBatch")
    }

    #[test]
    fn split_extracts_vectors_and_drops_columns() {
        let dim = 16;
        let schema = schema_id_title_emb(dim);
        let opts = SupertableOptions::new(schema.clone(), vec![fc("title")], vec![vc("emb", dim)])
            .expect("valid options");

        let batch = build_batch(schema, 4, dim);
        let SplitBatch {
            scalar, vectors, ..
        } = split_vectors(&batch, &snapshot(opts)).expect("split should succeed");

        // Scalar batch keeps only title in schema order
        // (vector columns dropped; the supertable's writer
        // prepends `_id` separately at append time, which
        // split_vectors does not).
        let names: Vec<_> = scalar
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(names, vec!["title"]);
        assert_eq!(scalar.num_rows(), 4);
        assert_eq!(scalar.num_columns(), 1);

        // One vector slice for emb, length n_rows * dim.
        assert_eq!(vectors.len(), 1);
        assert_eq!(vectors[0].len(), 4 * dim);
        // Spot-check value ordering: row 2 col 3 = 2*16+3 = 35.
        assert_eq!(vectors[0][2 * dim + 3], 35.0);
    }

    #[test]
    fn split_rejects_batch_without_the_vector_column() {
        let dim = 16;
        let schema = schema_id_title_emb(dim);
        let opts = SupertableOptions::new(schema.clone(), vec![fc("title")], vec![vc("emb", dim)])
            .expect("valid options");

        let other_schema = Arc::new(Schema::new(vec![Field::new(
            "title",
            DataType::LargeUtf8,
            false,
        )]));
        let other_batch = RecordBatch::try_new(
            other_schema,
            vec![Arc::new(LargeStringArray::from(vec!["a", "b"]))],
        )
        .expect("build batch");

        let err = split_vectors(&other_batch, &snapshot(opts)).expect_err("expected error");
        assert!(matches!(err, BuildError::VectorColumnMissing { column } if column == "emb"));
    }

    #[test]
    fn split_keeps_null_vector_rows() {
        let dim = 16;
        // A nullable vector column: a null row has no vector.
        let schema = Arc::new(Schema::new(vec![
            Field::new("title", DataType::LargeUtf8, false),
            Field::new("emb", fixed_list_f32(dim), true),
        ]));
        let opts = SupertableOptions::new(schema.clone(), vec![fc("title")], vec![vc("emb", dim)])
            .expect("valid options");

        // Row 1 is null, and its slot's lanes are null too, as an Arrow
        // list builder leaves them: only a present vector's lanes count.
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let values: Float32Array = (0..3 * dim)
            .map(|i| (!(dim..2 * dim).contains(&i)).then_some(i as f32))
            .collect();
        let nulls = NullBuffer::from(vec![true, false, true]);
        let fsl =
            FixedSizeListArray::try_new(item_field, dim as i32, Arc::new(values), Some(nulls))
                .expect("build FSL with nulls");

        let titles = LargeStringArray::from(vec!["a", "b", "c"]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(titles), Arc::new(fsl)])
            .expect("build batch");

        let split = split_vectors(&batch, &snapshot(opts)).expect("a null vector is a row");
        assert_eq!(split.scalar.num_rows(), 3);
        assert_eq!(split.vectors[0].len(), 3 * dim, "a slot for every row");
        let row_nulls = split.nulls[0].as_ref().expect("row 1 is null");
        assert_eq!(
            (0..3).map(|r| row_nulls.is_valid(r)).collect::<Vec<_>>(),
            vec![true, false, true]
        );
        assert_eq!(
            split.present_vector_elems(),
            2 * dim,
            "only the two rows with a vector are metered"
        );
    }

    #[test]
    fn split_reports_no_nulls_when_every_row_has_a_vector() {
        let dim = 16;
        let schema = schema_id_title_emb(dim);
        let opts = SupertableOptions::new(schema.clone(), vec![fc("title")], vec![vc("emb", dim)])
            .expect("valid options");
        let batch = build_batch(schema, 4, dim);
        let split = split_vectors(&batch, &snapshot(opts)).expect("split should succeed");
        assert!(split.nulls[0].is_none());
    }

    #[test]
    fn split_succeeds_with_zero_vector_columns() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "title",
            DataType::LargeUtf8,
            false,
        )]));
        let opts = SupertableOptions::new(schema.clone(), vec![fc("title")], vec![])
            .expect("valid options");

        let titles = LargeStringArray::from(vec!["x", "y"]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(titles)]).expect("build batch");

        let SplitBatch {
            scalar, vectors, ..
        } = split_vectors(&batch, &snapshot(opts)).expect("split should succeed");
        assert_eq!(scalar.num_rows(), 2);
        assert_eq!(scalar.num_columns(), 1);
        assert_eq!(vectors.len(), 0);
    }

    #[test]
    fn split_preserves_scalar_column_order() {
        // Schema: a, vec_emb, b, vec_other, c — scalar projection
        // should produce [a, b, c] in that order.
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::UInt64, false),
            Field::new("emb", fixed_list_f32(16), false),
            Field::new("b", DataType::UInt64, false),
            Field::new("other", fixed_list_f32(16), false),
            Field::new("c", DataType::UInt64, false),
        ]));
        let opts =
            SupertableOptions::new(schema.clone(), vec![], vec![vc("emb", 16), vc("other", 16)])
                .expect("valid options");

        let n = 2;
        let dim = 16;
        let a = UInt64Array::from(vec![10u64, 20]);
        let b = UInt64Array::from(vec![30u64, 40]);
        let c = UInt64Array::from(vec![50u64, 60]);
        let fsl1 = build_fsl(vec![0.0; n * dim], dim);
        let fsl2 = build_fsl(vec![1.0; n * dim], dim);
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(a),
                Arc::new(fsl1),
                Arc::new(b),
                Arc::new(fsl2),
                Arc::new(c),
            ],
        )
        .expect("build batch");

        let SplitBatch {
            scalar, vectors, ..
        } = split_vectors(&batch, &snapshot(opts)).expect("split should succeed");
        let names: Vec<_> = scalar
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect();
        assert_eq!(names, vec!["a", "b", "c"]);
        assert_eq!(vectors.len(), 2);
        assert_eq!(vectors[0].len(), n * dim);
        assert_eq!(vectors[1].len(), n * dim);
        // The two vector slices are disjoint (different fill).
        assert_eq!(vectors[0][0], 0.0);
        assert_eq!(vectors[1][0], 1.0);
    }

    #[test]
    fn split_rejects_inner_lane_null() {
        // An FSL whose list-level null buffer is all-valid, but whose
        // inner Float32Array carries a null lane inside a present vector
        // (`collect_first_null_lanes`).
        let dim = 16;
        let schema = schema_id_title_emb(dim);
        let opts = SupertableOptions::new(schema.clone(), vec![fc("title")], vec![vc("emb", dim)])
            .expect("valid options");

        // Three rows; the inner f32 buffer has a null at flat index 1
        // (row 0, lane 1). The FSL itself has no row-level nulls.
        const NULL_LANE_FLAT_INDEX: usize = 1;
        let n_rows = 3;
        let item_field = Arc::new(Field::new("item", DataType::Float32, true));
        let mut builder = Float32Array::builder(n_rows * dim);
        for i in 0..(n_rows * dim) {
            if i == NULL_LANE_FLAT_INDEX {
                builder.append_null();
            } else {
                builder.append_value(i as f32);
            }
        }
        let values = builder.finish();
        let fsl = FixedSizeListArray::try_new(item_field, dim as i32, Arc::new(values), None)
            .expect("build FSL with inner null");

        let titles = LargeStringArray::from(vec!["a", "b", "c"]);
        let batch = RecordBatch::try_new(schema, vec![Arc::new(titles), Arc::new(fsl)])
            .expect("build batch");

        let err = split_vectors(&batch, &snapshot(opts)).expect_err("expected error");
        match err {
            BuildError::VectorColumnHasNulls {
                column,
                first_nulls,
            } => {
                assert_eq!(column, "emb");
                // The first null lives at flat index 1.
                assert_eq!(first_nulls, vec![NULL_LANE_FLAT_INDEX]);
            }
            other => panic!("expected VectorColumnHasNulls, got {:?}", other),
        }
    }

    #[test]
    fn split_returns_zero_copy_view_into_batch() {
        let dim = 16;
        let schema = schema_id_title_emb(dim);
        let opts = SupertableOptions::new(schema.clone(), vec![fc("title")], vec![vc("emb", dim)])
            .expect("valid options");
        let batch = build_batch(schema, 4, dim);

        let SplitBatch { vectors, .. } =
            split_vectors(&batch, &snapshot(opts)).expect("split should succeed");
        // Compare the slice's pointer to the underlying Float32Array's
        // values pointer in the original batch — they must be the
        // same memory (zero-copy contract).
        // schema is [title, emb] — emb is at column index 1.
        let original = batch
            .column(1)
            .as_any()
            .downcast_ref::<FixedSizeListArray>()
            .expect("FSL")
            .values()
            .as_any()
            .downcast_ref::<Float32Array>()
            .expect("Float32Array")
            .values()
            .as_ptr();
        assert_eq!(vectors[0].as_ptr(), original);
    }
}
