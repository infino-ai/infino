//! A statement over small tables plans on one partition.

use std::sync::Arc;

use arrow_array::{Array, LargeStringArray, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use infino::{IndexSpec, connect};

fn plan_text(batches: &[RecordBatch]) -> String {
    let mut out = String::new();
    for b in batches {
        let col = b.column(b.num_columns() - 1);
        if let Some(s) = col.as_any().downcast_ref::<StringArray>() {
            for i in 0..s.len() {
                out.push_str(s.value(i));
                out.push('\n');
            }
        } else if let Some(s) = col.as_any().downcast_ref::<LargeStringArray>() {
            for i in 0..s.len() {
                out.push_str(s.value(i));
                out.push('\n');
            }
        }
    }
    out
}

#[test]
fn a_grouped_count_over_a_few_rows_plans_no_repartition() {
    let db = connect("memory://").expect("connect");
    let schema = Arc::new(Schema::new(vec![Field::new(
        "k",
        DataType::LargeUtf8,
        false,
    )]));
    let t = db
        .create_table("few", schema.clone(), IndexSpec::new())
        .expect("create");
    let keys = LargeStringArray::from(vec!["a", "b", "a", "c"]);
    t.append(
        &RecordBatch::try_new(schema, vec![Arc::new(keys)]).expect("batch"),
        None,
    )
    .expect("append");

    let explained = db
        .query_sql("EXPLAIN SELECT k, count(*) FROM few GROUP BY k")
        .expect("explain");
    let plan = plan_text(&explained);
    assert!(
        !plan.contains("RepartitionExec"),
        "a statement over 4 rows plans on one partition:\n{plan}"
    );

    let counted = db
        .query_sql("SELECT k, count(*) AS n FROM few GROUP BY k ORDER BY k")
        .expect("query");
    let rows: usize = counted.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(rows, 3, "one group per key");
}
