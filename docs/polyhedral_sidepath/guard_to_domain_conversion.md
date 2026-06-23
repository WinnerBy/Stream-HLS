# Guard-to-Domain Conversion (Round 18)

Mirrors workspace doc: `analysis_docs/44_guard_to_domain_conversion.md`.

## Summary

Round 18 enables guarded `affine.if` accesses to contribute ISL footprints and dependence evidence when MLIR already merged guard integer sets into access relations.

## Key files

```text
include/streamhls/Analysis/Polyhedral/PolyhedralGuardDomain.h
lib/Analysis/Polyhedral/PolyhedralGuardDomain.cpp
lib/Analysis/Polyhedral/PolyhedralAccessFootprint.cpp  (guard gate fix)
lib/Analysis/Polyhedral/PolyhedralScopBuilder.cpp     (finalize + summary)
lib/Analysis/Polyhedral/PolyhedralDataflowGraph.cpp     (unconverted vs converted)
lib/Analysis/Polyhedral/PolyhedralAnalysisUtils.cpp     (scf.if → Unknown)
lib/Analysis/Polyhedral/PolyhedralDump.cpp                (status/reason/counts)
```

## Synthetic tests

```text
test/polyhedral_synthetic/guarded_positive_index.mlir
test/polyhedral_synthetic/guarded_upper_bound.mlir
test/polyhedral_synthetic/guarded_2d_slice.mlir
test/polyhedral_synthetic/guarded_disjoint_writes.mlir
test/polyhedral_synthetic/guarded_unsupported.mlir
```

## JSON fields (schema v1 compatible)

Per access instance:

- `guard_to_domain_status`
- `guard_to_domain_reason`

In `isl_conversion`:

- `guard_to_domain_converted_count`
- `guard_to_domain_failed_count`
- `guarded_access_supported` (true when all affine-if guards convert)

## Boundaries

Default pipeline and HLS C emit unchanged. FIFO remains conservative for converted guards.
