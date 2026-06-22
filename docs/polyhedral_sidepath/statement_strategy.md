# Statement Strategy (Repo Summary)

Source: workspace `analysis_docs/27_statement_model_strategy_for_streamhls_polyhedral.md`

## Decision

Do **not** run Polymer `ExtractScopStmt` / `Reg2Mem` on main Stream-HLS IR.

Build Stream-HLS-owned synthetic statements on original affine IR instead.

## Why Not Main-IR Extraction

Stream-HLS downstream passes assume in-place affine/dataflow IR:

```text
affine.for / affine.load / affine.store
  -> DFG
  -> FIFO conversion
  -> scheduling / task lowering
  -> HLS C
```

Polymer extraction replaces loop-body ops with `func.call @S*` shells and mutates IR shape.

## Current MVP Route

```text
write-rooted-with-fallback
```

1. one stmt per `affine.store` + preceding loads in same block;
2. remaining block accesses -> `AffineBlock` stmt;
3. any still-unassigned access -> `AccessCentric` fallback.

Access-centric is bootstrap/fallback only, not the primary model.

## Future

- P1: loop-nest / DFG-node grouping;
- P2: analysis-clone Polymer extraction for comparison/writeback only;
- future Stream-HLS passes may consume `PolyhedralStmt` / `PolyhedralAccess` facts.
