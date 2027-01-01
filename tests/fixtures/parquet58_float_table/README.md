A connection root holding one table, `prices`, of three superfiles written by
the engine at commit `c6b88ff7`, on parquet 58.3 (each file's `created_by` is
`parquet-rs version 58.3.0`). Each superfile holds 300 rows of `seq`
(`Int64`), `price` (`Float64`) and `score` (`Float32`); the float columns hold
NaN, `-0.0`, `0.0`, nulls and ordinary values on both sides of zero, so the
files' statistics carry every float bound parquet 58 wrote.

The compatibility test copies it, appends superfiles written by the current
engine, and checks that queries across the old and new files answer as
DataFusion does over the same rows in memory, before and after `optimize`.

## Regenerating

Regenerate only if parquet 58's files must change, which they should not: the
point of the fixture is that old files keep working. At commit `c6b88ff7`, add
`examples/gen_float_stats_fixture.rs` holding the `FILES`, `ROWS_PER_FILE`,
`price` and `score` items of the test, followed by:

```rust
use std::sync::Arc;

use infino::{
    IndexSpec,
    arrow_array::{Float32Array, Float64Array, Int64Array, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect,
};

fn main() {
    let root = std::env::args().nth(1).expect("output directory");
    let schema = Arc::new(Schema::new(vec![
        Field::new("seq", DataType::Int64, false),
        Field::new("price", DataType::Float64, true),
        Field::new("score", DataType::Float32, true),
    ]));
    let db = connect(&root).expect("connect");
    let table = db
        .create_table("prices", Arc::clone(&schema), IndexSpec::new())
        .expect("create");
    for file in 0..FILES {
        let seqs: Vec<i64> = (file * ROWS_PER_FILE..(file + 1) * ROWS_PER_FILE).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(seqs.clone())),
                Arc::new(Float64Array::from(seqs.iter().map(|&s| price(s)).collect::<Vec<_>>())),
                Arc::new(Float32Array::from(seqs.iter().map(|&s| score(s)).collect::<Vec<_>>())),
            ],
        )
        .expect("batch");
        table.append(&batch, None).expect("append");
    }
}
```

then `cargo run --example gen_float_stats_fixture -- <dir>` and copy `<dir>`
here, leaving out `_supertable/.lock`.
