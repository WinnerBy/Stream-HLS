# Sidepath Manifest (Repo Summary)

Source: workspace `analysis_docs/26_polyhedral_mvp_sidepath_file_manifest.md`

## Branch / Scope

```text
Branch: polyhedral-isl-mvp
Repository: Stream-HLS
Purpose: dump-only polyhedral/ISL analysis sidepath
Default pipeline impact: none
HLS C impact: none
```

## Added This Round

Code:

```text
include/streamhls/Analysis/Polyhedral/PolyhedralAnalysisUtils.h
lib/Analysis/Polyhedral/PolyhedralAnalysisUtils.cpp
docs/polyhedral_sidepath/*
```

Extended:

```text
PolyhedralStmt.h / PolyhedralAccess.h / PolyhedralScop.h
PolyhedralScopBuilder.cpp
PolyhedralDump.cpp
IslConversion.h / IslConversion.cpp
Polyhedral/CMakeLists.txt
```

## Direct Dependencies Now Used

```text
streamhls/Support/AffineMemAccess.h
  getOpIndexSet
  MemRefAccess::getAccessRelation
mlir/Dialect/Affine/Analysis/AffineStructures.h
MLIR_StreamHLS_Support
optional PollyISL (CMake option on)
```

## Explicit Non-Dependencies

```text
Polymer ExtractScopStmt / Reg2Mem on main IR
Pluto / OpenScop / CLooG
Polly ScopBuilder / DependenceInfo / ScheduleOptimizer
default pipeline insertion
HLS C emit changes
```

## Verification

```bash
cmake --build Stream-HLS/build --target streamhls-opt
streamhls-opt ... -streamhls-dump-polyhedral-info
```

Confirmed:

- grouped write-rooted statements;
- access-centric fallback only when needed;
- real Presburger domain/relation text;
- guarded accesses on affine.if / gemm;
- option-on ISL smoke;
- no default pipeline change.

Update rule: any sidepath dependency change must update both this repo summary and workspace manifest `analysis_docs/26_polyhedral_mvp_sidepath_file_manifest.md`.
