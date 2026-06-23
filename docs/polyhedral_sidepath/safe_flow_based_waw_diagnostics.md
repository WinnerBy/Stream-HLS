# Safe Flow-Based WAW Diagnostics

Round 26 optional experiment. Full audit and design: workspace `analysis_docs/52_safe_flow_based_waw_diagnostics.md`.

## Enable

```bash
streamhls-opt kernel.mlir \
  -streamhls-dump-polyhedral-info='format=json compute-deps enable-flow-waw sidecar-output=/tmp/out.json'
```

Default off. Requires `compute-deps` for structural WAW baseline and cross-check.

## Guards

- Faithful original schedule tree (`isScheduleTreeSemanticsFaithful`)
- Complexity limits: statements ≤ 12, writes ≤ 16, loop depth ≤ 8
- ISL max-operations quota during flow

## StrictWAW-style flow

Polly reference: `extern/llvm-project/polly/lib/Analysis/DependenceInfo.cpp`

```
sink = writes
must_source = writes
may_source = reads
schedule = trusted derived schedule map
must_dependence = strict WAW (no intermediate read on must path)
```

## JSON

- `flow_waw_diagnostics`
- `flow_waw_summary` (+ counter aliases)

## Tests

`test/polyhedral_synthetic/flow_waw_*.mlir` — run with `enable-flow-waw` via baseline script `FLOW_WAW_KERNELS`.

> Round 27: live `flowDependenceMap` + structural `relationMap`. See `live_isl_evidence_plumbing.md`.
> Round 28: `evidence_refs`, `proof_status_v2`, structural WAW refs on flow diagnostics. See `polyhedral_evidence_core_consolidation.md`.
