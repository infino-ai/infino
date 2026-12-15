// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright The Infino Authors

//! A statement reads a table narrowed to the columns it names, and answers
//! as it would over every column.

use std::sync::Arc;

use arrow_array::{Int64Array, LargeStringArray, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use infino::{IndexSpec, connect};

fn rows(batches: &[RecordBatch]) -> Vec<String> {
    let mut out = Vec::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            let cells: Vec<String> = batch
                .columns()
                .iter()
                .map(|column| {
                    arrow::util::display::array_value_to_string(column, row).expect("display")
                })
                .collect();
            out.push(cells.join("|"));
        }
    }
    out
}

#[test]
fn narrowed_statements_answer_as_whole_row_ones_do() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let db = connect(dir.path().to_str().expect("utf-8")).expect("connect");
    // Wide enough that every statement here leaves most columns out.
    let mut fields = vec![
        Field::new("k", DataType::LargeUtf8, false),
        Field::new("Mixed", DataType::Int64, true),
        Field::new("x.y", DataType::LargeUtf8, true),
    ];
    for i in 0..60 {
        fields.push(Field::new(format!("c{i}"), DataType::Int64, true));
    }
    let schema = Arc::new(Schema::new(fields));
    let t = db
        .create_table("wide", schema.clone(), IndexSpec::new())
        .expect("create");
    let mut columns: Vec<Arc<dyn arrow_array::Array>> = vec![
        Arc::new(LargeStringArray::from(vec!["a", "b", "a", "c"])),
        Arc::new(Int64Array::from(vec![Some(1), None, Some(3), Some(4)])),
        Arc::new(LargeStringArray::from(vec![
            Some("p"),
            Some("q"),
            None,
            Some("p"),
        ])),
    ];
    for i in 0..60 {
        columns.push(Arc::new(Int64Array::from(vec![i, i + 1, i + 2, i + 3])));
    }
    t.append(&RecordBatch::try_new(schema, columns).expect("batch"), None)
        .expect("append");

    let same = |narrow: &str, whole: &str| {
        for _ in 0..2 {
            // The second run plans from the kept statement.
            let n = rows(&db.query_sql(narrow).expect(narrow));
            let w = rows(&db.query_sql(whole).expect(whole));
            assert_eq!(n, w, "{narrow} against {whole}");
            assert!(!n.is_empty(), "{narrow} returns rows");
        }
    };
    same(
        r#"SELECT k, "Mixed" FROM wide ORDER BY k, "Mixed""#,
        r#"SELECT k, "Mixed" FROM (SELECT * FROM wide) s ORDER BY k, "Mixed""#,
    );
    same(
        r#"SELECT k, COUNT(*) AS n FROM wide WHERE "x.y" = 'p' GROUP BY k ORDER BY k"#,
        r#"SELECT k, COUNT(*) AS n FROM (SELECT * FROM wide) s WHERE "x.y" = 'p' GROUP BY k ORDER BY k"#,
    );
    same(
        "SELECT COUNT(*) FROM wide",
        "SELECT COUNT(*) FROM (SELECT * FROM wide) s",
    );
    same(
        "SELECT c59 + c0 AS v FROM wide WHERE c3 > 4 ORDER BY v",
        "SELECT c59 + c0 AS v FROM (SELECT * FROM wide) s WHERE c3 > 4 ORDER BY v",
    );
    same(
        "SELECT a.k, b.c1 FROM wide a JOIN wide b ON a.k = b.k ORDER BY 1, 2",
        "SELECT a.k, b.c1 FROM (SELECT * FROM wide) a JOIN (SELECT * FROM wide) b ON a.k = b.k ORDER BY 1, 2",
    );
    same(
        "SELECT * FROM (SELECT k, c7 FROM wide) s ORDER BY k, c7",
        "SELECT k, c7 FROM (SELECT * FROM wide) s ORDER BY k, c7",
    );
}
