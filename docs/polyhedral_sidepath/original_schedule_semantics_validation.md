# Original ISL Schedule Semantics Validation (Round 24)

Mirror of workspace doc `analysis_docs/50_original_schedule_semantics_validation.md`.

## Summary

- **Principle:** wrong schedule proof is worse than missing proof.
- **Fix:** interleaved stmts use `loop_dims_then_stmt_order`; separate loops use `stmt_block_then_loop_dims`.
- **Trust:** WAW/PDFG use `isl_schedule_tree` only when `schedule_semantics_class` is `faithful_simple_loop_nest` or `faithful_mixed_regular_nest`.

## New JSON fields

```json
"schedule_semantics_class": "faithful_simple_loop_nest | partial_mixed_depth | ...",
"schedule_dimension_order": "loop_dims_then_stmt_order | stmt_block_then_loop_dims | unknown",
"schedule_false_order_guard": false
```

## Tests

- `test/polyhedral_synthetic/schedule_semantics_interleaved_same_loop.mlir`
- `test/polyhedral_synthetic/schedule_semantics_nested_loop.mlir`
- `test/polyhedral_synthetic/schedule_semantics_mixed_depth_unsupported.mlir`
- `test/polyhedral_synthetic/schedule_semantics_false_order_guard.mlir`

## Baseline

```bash
./scripts/run_polyhedral_sidepath_baseline.sh synthetic
./scripts/run_polyhedral_sidepath_baseline.sh selected
```

Round 28: pair-level schedule trust facts and `proof_status_v2` on schedule-backed diagnostics. See `polyhedral_evidence_core_consolidation.md`.
