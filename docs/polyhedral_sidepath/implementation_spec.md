# Polyhedral MVP Implementation Spec (Repo Summary)

Source: workspace `analysis_docs/24_polyhedral_mvp_implementation_spec.md`

## Goal

Explicit pass:

```text
streamhls-dump-polyhedral-info
```

Properties:

- default pipeline unchanged;
- HLS C unchanged;
- no Pluto/OpenScop/CLooG/Polly high-level optimizer;
- ISL via `PollyISL` + `isl/isl-noexceptions.h` when CMake option is on;
- diagnostics only.

## Phases

### Phase 0/1

CMake option `STREAMHLS_ENABLE_POLYHEDRAL=OFF`, pass registration, affine op counts.

### Phase 2

Stable ids, affine map dump, guard detection, Presburger domain text.

### Phase 2.5

Grouped `PolyhedralStmt`:

```text
default: write-rooted
fallback: affine-block
final fallback: access-centric
```

Dump stmt kind, domain, schedule, access list, lexical order.

### Phase 3

Real domain/relation extraction via `AffineMemAccess`:

- `getOpIndexSet`
- `MemRefAccess::getAccessRelation`

ISL conversion API stubs; full relation conversion still pending.

### Phase 4+

Guarded reduction classes, union maps, dependence diagnostics, DFG/FIFO annotation.

## Round 22 update

Capability re-audit vs Polymer (`extern/Polygeist/tools/polymer`) and Polly/ISL (`extern/llvm-project/polly`). See `polyhedral_capability_audit_against_polymer_polly.md` and workspace `48_polyhedral_capability_audit_against_polymer_polly.md`. Diagnostics-only scope unchanged; P0 gaps: schedule order, WAW closure, locals coverage.

## Round 23 update

Original execution `isl_schedule` tree + `derived_schedule_map` from `isl_schedule_get_map`. WAW uses `isl_schedule_lex_lt` intersection; dependence flow prefers schedule-tree map. Flow-based WAW still disabled. See `original_isl_schedule_tree_and_waw_closure.md`.

## Round 24 update

Schedule tree semantics validated against MLIR loop nesting: interleaved stmts use `loop_dims_then_stmt_order`; trust gating for WAW/PDFG when `schedule_semantics_class` is faithful. See `original_schedule_semantics_validation.md`.

## Round 25 update

MLIR loop-tree schedule builder for mixed-regular nests (`faithful_mixed_regular_nest`); gesummv/gemm schedule-available when affine prep succeeds. See `mixed_regular_schedule_tree_construction.md`.

## Current Status

Branch: `polyhedral-isl-mvp`

Implemented:

- grouped statement builder
- ISL domain/schedule + access relation conversion (limited)
- scop union dump
- backward slice utils
- human/json dump with `scop_unions`

Verified:

- default/off build
- option-on ISL smoke `{ [i] : 0 <= i <= 3 }`
- synthetic affine / two-store / affine.if
- `gesummv`, `gemm` **input-linalg** via `validation_pipeline.md`
- kernel MLIR compatibility smoke (secondary)

Round 4: real ISL unions, symbol support, shared-load diagnostics, `IslCtxOwner`.
Round 5: per-statement access instances, coverage report.
Round 6: coverage-aware dependence diagnostics (`compute-deps`), `PolyhedralDependence.h/cpp`.
Round 7: PDFG diagnostics (`dump-dataflow-graph`), streamability classification, DSE features.
Round 8: PDFG edge attribution, distance summary, FIFO opportunity estimates, WAW hazard candidates.
Round 9: reduction/accumulator classification, update-op recognition, PDFG/FIFO annotation.
Round 10: partition opportunity diagnostics and DSE feature export (`dump-partition-opportunities`).
Round 11: PDFG vs Stream-HLS/codo comparison and optional HLS prep plan (`dump-hls-prep-plan`).
Round 12: JSON sidecar schema v1 (`schema_version=1`), `sidecar-output`, baseline sweep script.
Round 13: polyhedral core audit; see `polyhedral_core_audit.md` and workspace `39_polyhedral_core_audit_and_gap_analysis.md`.
Round 14: ISL-backed dependence distance; see `isl_backed_dependence_distance.md`.
Round 15: structured dependence facts; see `structured_isl_dependence_edges.md`.

Round 28: evidence core consolidation; see `polyhedral_evidence_core_consolidation.md`.

Round 29: polyhedral-centric architecture; evidence layer is not constrained to old PDFG. See `polyhedral_centric_hls_architecture.md`.

Round 30: ProducerConsumerProof + MemoryPlan on evidence core. See `producer_consumer_proof_and_memory_plan.md`.
