# Mixed-Regular ISL Schedule Tree Construction (Round 25)

Mirror of `analysis_docs/51_mixed_regular_schedule_tree_construction.md`.

## Summary

- MLIR affine loop/block tree → `isl_schedule*` via Polymer-style walk
- `faithful_mixed_regular_nest` for regular mixed-depth nests (gesummv, gemm)
- `PolyhedralScheduleSite` metadata on each statement (optional JSON `schedule_site`)

## Tests

- `schedule_mixed_stmt_inner_loop.mlir`
- `schedule_mixed_two_inner_loops.mlir`
- `schedule_mixed_sequential_loops.mlir`
- `schedule_mixed_unsupported_irregular.mlir`
