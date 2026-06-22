# Sidepath Manifest (Repo Summary)

Source: workspace `analysis_docs/26_polyhedral_mvp_sidepath_file_manifest.md`

## Branch

```text
polyhedral-isl-mvp
```

## Added/Updated This Round

```text
include/streamhls/Analysis/Polyhedral/PolyhedralSliceUtils.h
lib/Analysis/Polyhedral/PolyhedralSliceUtils.cpp
lib/Analysis/Polyhedral/IslConversion.cpp   (Presburger -> ISL)
PolyhedralStmt/Access/Scop fields for ISL + unions
PolyhedralDump scop_unions section
.gitignore: build-polyhedral/
docs/polyhedral_sidepath/isl_backed_scop_plan.md
```

## Polymer Reference

Constraint-row -> ISL conversion pattern adapted from:

```text
extern/Polygeist/tools/polymer/lib/Support/IslScop.cc
```

Not used: `ExtractScopStmt`, `ScopStmt`, OpenScop, Pluto.

## Verification

- OFF/ON build
- simple affine ISL dump
- gemm/gesummv no crash
- default pipeline unchanged
