A vector-only table written by two releases from before the packed `_id`
sidecar, each appending to what the previous one left:

| Superfiles | Rows | Written by | `_id` sidecar | Rerank codec |
|---|---|---|---|---|
| 4 | 0 to 999 | `v0.5.3`, which created the table | none | `Sq8Residual`, the non-cosine default until `v0.5.4` |
| 4 | 1,000 to 1,999 | `v0.8.3` | raw `i128` array | `Sq16Adaptive` |

The table has an `n` column holding the row number and a 16-dimensional `emb`
column indexed under squared L2. Each row's vector is `vector(n)` in the
program below, so a test can rebuild any row without reading the fixture.

Neither file has an FTS index, so none of them has a blob version that marks
it as behind. The sidecar is what marks them: a file without one, or with the
raw layout, resolves hits through the Parquet `_id` pages.

## Regenerating

Regenerate only if an old format itself must change, which it should not: the
point of the fixture is that old tables keep working.

Make a detached worktree of this repository at `v0.5.3` and at `v0.8.3`. In a
scratch crate, put the program below in `src/main.rs` and this `Cargo.toml`,
with `TAGPATH` replaced by a tag's worktree:

```toml
[package]
name = "gen-vector-versions"
version = "0.0.0"
edition = "2024"

[dependencies]
infino = { path = "TAGPATH" }

[workspace]
```

For each tag in turn, copy its `Cargo.lock` and `rust-toolchain.toml` into the
crate and run it against the same `TABLE_ROOT`: `cargo run -- TABLE_ROOT
create` under `v0.5.3`, then `cargo run -- TABLE_ROOT append 1000` under
`v0.8.3`. Copy the result here without its `.lock` files.

```rust
use std::sync::Arc;

use infino::{
    IndexSpec, Metric,
    arrow_array::{FixedSizeListArray, Float32Array, Int64Array, RecordBatch},
    arrow_schema::{DataType, Field, Schema},
    connect,
};

const TABLE: &str = "vector_versions";
const DIM: i32 = 16;

fn vector(i: u64) -> Vec<f32> {
    let mut s = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..DIM)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 2_000) as f32 / 1_000.0 - 1.0
        })
        .collect()
}

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("n", DataType::Int64, false),
        Field::new(
            "emb",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIM),
            false,
        ),
    ]))
}

fn batch(lo: u64, hi: u64) -> RecordBatch {
    let n = Int64Array::from((lo..hi).map(|i| i as i64).collect::<Vec<_>>());
    let values = Float32Array::from((lo..hi).flat_map(vector).collect::<Vec<_>>());
    let emb = FixedSizeListArray::new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        DIM,
        Arc::new(values),
        None,
    );
    RecordBatch::try_new(schema(), vec![Arc::new(n), Arc::new(emb)]).expect("batch")
}

fn main() {
    let mut args = std::env::args().skip(1);
    let root = args.next().expect("table root");
    let phase = args.next().expect("phase");
    let conn = connect(&root).expect("connect");
    match phase.as_str() {
        "create" => {
            let spec = IndexSpec::new().vector("emb", DIM as usize, Metric::L2Sq);
            let t = conn.create_table(TABLE, schema(), spec).expect("create");
            t.append(&batch(0, 1_000)).expect("append");
        }
        "append" => {
            let lo: u64 = args.next().expect("lo").parse().expect("lo");
            let t = conn.open_table(TABLE).expect("open");
            t.append(&batch(lo, lo + 1_000)).expect("append");
        }
        p => panic!("unknown phase {p}"),
    }
}
```
