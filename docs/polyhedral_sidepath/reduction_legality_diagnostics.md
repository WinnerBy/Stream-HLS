# Reduction Legality Diagnostics (Round 20)

Workspace reference: `analysis_docs/46_reduction_legality_diagnostics.md`

## Summary

Round 20 strengthens reduction diagnostics by classifying each accumulator candidate with conservative legality status using ISL evidence from Rounds 14–19:

- structured dependence facts and distance
- schedule-filtered WAW diagnostics
- access footprints and guard-to-domain status
- PDFG self RAW edges

## Status enum

```text
isolatable | maybe_isolatable | blocked | unknown
```

## JSON fields (optional, schema v1 compatible)

Per reduction candidate: `legality_status`, `blocker_class`, `accumulator_footprint_class`, `loop_carried_distance_class`, `guard_class`, `waw_blocker_count`, related diagnostic/fact IDs, init/update/final access instance IDs, `legality_reason`.

Summary counters: `reduction_isolatable_count`, `reduction_maybe_isolatable_count`, `reduction_blocked_count`, `reduction_unknown_legality_count`, `reduction_waw_blocker_count`, `reduction_symbolic_distance_count`, `reduction_guarded_update_count`.

## Partition / HLS prep

- `isolate_reduction` confidence follows legality status.
- HLS prep emits `reduction` hints with legality-aware reasons.

## Synthetics

```text
reduction_simple_sum.mlir
reduction_guarded_update.mlir
reduction_external_waw_blocker.mlir
reduction_disjoint_output_write.mlir
reduction_symbolic_distance.mlir
```

## Boundaries

Diagnostics only. No accumulator privatization, FIFO, partition rewrite, or pipeline changes.

Round 28: reduction candidates add `proof_status_v2` and `evidence_refs` to WAW/fact links. See `polyhedral_evidence_core_consolidation.md`.
