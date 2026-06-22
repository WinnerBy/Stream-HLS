# Sidepath Manifest (Repo Summary)

Source: workspace `analysis_docs/26_polyhedral_mvp_sidepath_file_manifest.md`

## Branch

```text
polyhedral-isl-mvp
```

## Added/Updated Round 5

```text
include/streamhls/Analysis/Polyhedral/PolyhedralOriginalAccess (in PolyhedralAccess.h)
include/streamhls/Analysis/Polyhedral/PolyhedralCoverage.h
PolyhedralScop: originalAccesses + accessInstances
PolyhedralStmt: accessInstanceIds
PolyhedralScopBuilder: per-stmt instance cloning for shared loads
PolyhedralDump: coverage report + original_accesses + access_instances sections
docs/polyhedral_sidepath/access_instance_model.md
analysis_docs/31_access_instance_model_and_dependence_readiness.md
```

## Added/Updated Round 4

```text
include/streamhls/Analysis/Polyhedral/IslCtxOwner.h
include/streamhls/Analysis/Polyhedral/PolyhedralBuildOptions.h
lib/Analysis/Polyhedral/IslCtxOwner.cpp
lib/Analysis/Polyhedral/IslConversion.cpp   (symbols, inequalities, real unions, flow smoke)
lib/Analysis/Polyhedral/PolyhedralScopBuilder.cpp (shared-load diag, scop-local ctx)
lib/Analysis/Polyhedral/PolyhedralDump.cpp    (input_pipeline, isl_conversion, union stats)
lib/Analysis/DumpPolyhedralInfo.cpp           (pass metadata options)
lib/Support/AffineMemAccess.cpp               (symbol count in getAccessRelation setSpace)
docs/polyhedral_sidepath/validation_pipeline.md
scripts/run_polyhedral_sidepath.sh
test/polyhedral_synthetic/*.mlir
```

## Validation entry

Primary:

```bash
./scripts/run_polyhedral_sidepath.sh gesummv
```

Manual command documented in `validation_pipeline.md`.

## Default pipeline

Unchanged. Prep uses explicit `streamhls-base-kernel-pipeline debug-point=4`.

## HLS C emit

Unchanged.
