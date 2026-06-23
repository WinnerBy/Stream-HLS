# Access Instance Model (Repo Summary)

Source: workspace `analysis_docs/31_access_instance_model_and_dependence_readiness.md`

## Problem

First-owner-wins shared-load assignment dropped read maps from later statements.

## Solution

Two-level model:

```text
PolyhedralOriginalAccess  — one MLIR load/store op
PolyhedralAccess          — per-statement access instance
```

Each write-rooted statement creates its own read instances for backward-slice
loads, even when the same original load is shared.

## Key fields

- `PolyhedralScop::originalAccesses`
- `PolyhedralScop::accessInstances`
- `PolyhedralStmt::accessInstanceIds`
- `isClonedInstance` / `clonedFromAccessInstanceId`

## Diagnostics

```text
shared-load: originalOp O1 has read instances A1(S0) A3(S1)
```

## Coverage

Human/json `coverage:` section reports instance conversion metrics.

## Boundaries

Round 6: coverage-aware dependence diagnostics (`compute-deps`). Default pipeline / HLS C unchanged.
Round 7: PDFG diagnostics consume the same access instances (`dump-dataflow-graph`).
Round 8: PDFG edge attribution pairs producer/consumer access instances per memref.
Round 9: backward slice and access instances feed reduction/accumulator classification.
Round 11: access-instance attribution feeds optional HLS prep hints and JSON sidecar strategy.
Round 12: access counts appear in stable JSON `polyhedral_scop_summary`.

Round 13 audit: locals/guards still block ISL conversion for some instances; see
`polyhedral_core_audit.md`.

Round 18: per-instance `guard_to_domain_status` / `guard_to_domain_reason`; guarded
footprints available when conversion succeeds (`guard_to_domain_conversion.md`).
