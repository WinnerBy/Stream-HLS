# ISL-Backed Scop Plan (Repo Summary)

Source: workspace `analysis_docs/29_isl_backed_polyhedral_scop_plan.md`

## Goal

Upgrade grouped `PolyhedralScop` from Presburger text to ISL-backed dump:

```text
stmt ISL domain / schedule
access ISL read/write maps
scop union domain/read/write/schedule
```

## Conversion

Limited Presburger -> ISL via `isl_*_from_constraint_matrices`.

Adapted from Polymer `IslScop::createConstraintRows` (not full `ConvertToISL`).

Unsupported (MVP):

- locals, symbols, relation inequalities, guarded accesses
- full `isl_union_map` merge (textual join used)

## Backward Slice

Conservative SSA backward slice for write-rooted statements with fallback.

## Validation

- simple affine (ON): ISL domain/read/write/schedule OK
- gemm/gesummv: no crash; unions present
- default pipeline / HLS C unchanged
