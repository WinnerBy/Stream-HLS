# ISL-Backed Scop Plan (Repo Summary)

Source: workspace `analysis_docs/29_isl_backed_polyhedral_scop_plan.md`

## Goal

Upgrade grouped `PolyhedralScop` from Presburger text to ISL-backed dump:

```text
stmt ISL domain / schedule
access ISL read/write maps
scop union domain/read/write/schedule
```

## Conversion (Round 4)

- `IslCtxOwner`: one `isl_ctx` per scop build
- Symbols (`p0`, …), relation inequalities supported
- Locals: precise `<unavailable: local/floordiv dims not supported: numLocals=N>`
- Guarded accesses: ISL via merged domain/relation
- Real `isl_union_set` / `isl_union_map` merge
- Dependence diagnostics: `--compute-deps` (RAW complete; WAR experimental; WAW deferred)

## Validation

Primary: `mlir/input/*.mlir` + `streamhls-base-kernel-pipeline debug-point=4`

See `validation_pipeline.md`.

Default pipeline / HLS C unchanged.

Instance-based unions and coverage report (Round 5).
Dependence diagnostics (Round 6): see `dependence_diagnostics.md`.
PDFG diagnostics (Round 7): see `polyhedral_dataflow_graph.md`.
