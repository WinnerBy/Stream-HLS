# Polyhedral Capability Audit vs Polymer and Polly

**Round 22** — read-only comparison audit. Full report:

```text
<workspace-root>/analysis_docs/48_polyhedral_capability_audit_against_polymer_polly.md
```

## Executive summary

The Stream-HLS polyhedral sidepath is a **diagnostics-first MLIR affine analysis pipeline** built on ISL (`PollyISL`). It **exceeds Polymer ISL mode** on dependence/footprint/WAW/reduction/banking/HLS planning, but **lags Polymer ISL and Polly** on schedule trees, full WAW flow, param contexts, and locals/delinearization.

## Strength tiers

| Tier | Examples |
| --- | --- |
| **Strong / ISL-backed** | RAW flow, access relation conversion (no locals), footprint overlap, structured dependence facts, ISL distance (primary path) |
| **Partial** | WAR flow, WAW via intersection+lexical filter, guard-to-domain (`affine.if`), symbolic distance subset |
| **Heuristic / HLS** | PDFG FIFO/streamability, partition, reduction/banking legality, HLS prep |
| **Unsupported** | `isl_schedule` optimize, WAW via `compute_flow`, Pluto/OpenScop, Polly codegen |

## Capability matrix (abbreviated)

| Capability | Strength | Class | vs Polymer | vs Polly |
| --- | --- | --- | --- | --- |
| Domain / access ISL | Strong* | MLIR+ISL | Borrowed encoding | Similar maps |
| Schedule | Weak | Custom maps | **Gap** | **Gap** (no tree) |
| RAW deps | Strong | ISL flow | **Ahead** | Partial (map vs tree) |
| WAW | Medium | Custom ISL | Partial | **Gap** |
| Distance | Medium | ISL walk | N/A | Partial |
| Footprint | Strong | ISL sets | N/A | Partial |
| Reduction/banking | Heuristic | Custom rules | N/A | **Gap** (no RED deps) |
| HLS planning | Heuristic | Sidepath-only | N/A | N/A |

\*Without locals/floordiv.

## ISL APIs in use

Core: `isl_*_from_constraint_matrices`, `isl_union_access_info_compute_flow`, `isl_map_range`, `isl_set_intersect/subtract`, `isl_map_apply_range/reverse`, `isl_set_dim_min/max`, constraint walkers for distance.

**Not used:** `isl_schedule_*`, `isl_schedule_constraints_compute_schedule`, `set_kill`, Pluto.

## Custom logic (high risk)

- Lexical WAW schedule filter
- Reduction/banking legality rule engines
- FIFO/partition confidence from heuristics
- Constant-slice banking dim only

## Maybe sources (top)

| Source | Fix direction | Priority |
| --- | --- | --- |
| Same-stmt WAW unknown | Schedule order / `lex_lt` | P0 |
| WAW flow deferred | Polly StrictWAW or safe flow | P0 |
| Symbolic bounds | Assumed param context | P1 |
| Banking dim -1 | Range-based inference | P1 |
| FIFO maybe on guards | Predicate-aware flow | P2 |

## Roadmap

- **P0:** schedule order facts, WAW closure, locals/coverage
- **P1:** live ISL maps, param contexts, ISL reduction deps, guard policy
- **P2:** HLS FIFO/partition refinement
- **P3:** annotations, schedule optimizer (future transform)

## Do not import

`scop.stmt` extraction, Polly LLVM front-end, OpenScop/CLooG writeback, Polly CodeGen, bundled Pluto.

Default pipeline and HLS C: unchanged.

Round 24: schedule tree semantics validated for simple loop nests; trust gating for schedule-backed WAW/PDFG. See `original_schedule_semantics_validation.md`.

Round 25: mixed-regular nests via MLIR loop-tree walk (`faithful_mixed_regular_nest`). See `mixed_regular_schedule_tree_construction.md`.

Round 28: evidence core consolidation and `ready_for_pdfg_v2` readiness gate. See `polyhedral_evidence_core_consolidation.md`.
