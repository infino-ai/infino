A vector table written by release 1.4.1 (`id`, `title` with a text index, `emb` with a 16-wide cosine vector index): four commits of 150 rows, each followed by an `optimize`, with `vector.user_cell_count` and `vector.hidden_cell_count` set to 4. The default router saved no centroid graph with it.

`v1_4_1_vector_table_graph` holds the same rows written with `vector.ivf_router: centroid_graph`, so it carries a saved centroid graph. `v1_4_1_vector_table_graph_steps` was also written with `vector.centroid_graph_as_steps: true`, so its graph is a base and the changes to it.

Earlier manifests, and index-state and part files that the last manifest does not use, were removed to keep the fixtures small. `tests/old_vector_table.rs` opens each table with the current engine and searches it before and after appends, optimizes and a delete. Regenerate only if the old format itself must change, which it should not: the point of the fixtures is that old tables keep working.
