# Polyhedral Core Audit and Gap Analysis

**Round 13** — read-only capability audit of the polyhedral sidepath on branch `polyhedral-isl-mvp`.

**Round 22** — extended comparison vs Polymer and Polly/ISL: `polyhedral_capability_audit_against_polymer_polly.md` (repo) and workspace `48_polyhedral_capability_audit_against_polymer_polly.md`.

Full Round 13 report (workspace):

```text
<workspace-root>/analysis_docs/39_polyhedral_core_audit_and_gap_analysis.md
```

## Summary

| Area | Verdict |
| --- | --- |
| Kernel-specific production logic | **None found** |
| ISL usage | RAW/WAR flow + constraint conversion are ISL-backed; PDFG distance/FIFO/partition use **text_fallback** on serialized relations |
| WAW dependence | **Stub** — structural multi-writer hazards only |
| High-confidence labels | FIFO `yes`, streamable, partition `high` require ISL-backed distance (Round 14) |
| Recommended next round | **ISL-backed dependence distance extraction** |

## Round 13 conservative fixes

- `localsSupported=false`, `guardedAccessSupported=false` in `PolyhedralScop.h`
- `distance.source` on PDFG edges (`text_fallback`)
- Partition `high` blocked when distance is text-derived
- HLS prep `json_sidecar` hint: `partial` / `medium`
- `computeFlowSmoke` empty vs succeeded fix

## Diagnostic vs legality

These outputs are **heuristic diagnostics**, not transformation legality evidence, unless backed by ISL schedule distance and complete WAW/guard analysis:

- `fifo.candidate = yes`
- `streamability = streamable`
- `partition.confidence = high`
- `hls_prep.overall_readiness = ready`

## Validation

```bash
./scripts/run_polyhedral_sidepath_baseline.sh synthetic
./scripts/run_polyhedral_sidepath_baseline.sh selected
```

Default pipeline and HLS C emit: unchanged.

## Round 18 update

`guardedAccessSupported` is now set from per-access `guard_to_domain` conversion status. `affine.if` guards merged by MLIR into access relations can produce ISL footprints; `scf.if` remains unsupported.

## Round 22 update

Re-audit vs Polymer/Polly: sidepath is strong on HLS diagnostics (footprint, WAW layer, reduction/banking legality, JSON); weak on `isl_schedule` tree, flow-based WAW, RED dependence, and param assumed/invalid contexts. See `polyhedral_capability_audit_against_polymer_polly.md`.

## Round 23 update

P0 partial address: original `isl_schedule` tree construction and schedule-backed WAW (`isl_union_map_lex_lt_union_map`). Flow-based WAW still deferred. See `original_isl_schedule_tree_and_waw_closure.md`.
