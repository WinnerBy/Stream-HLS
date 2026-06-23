# Live ISL Evidence Plumbing

Round 27. Full audit: workspace `analysis_docs/53_live_isl_evidence_plumbing.md`.

> Round 28: live read/write union maps on scop; see `polyhedral_evidence_core_consolidation.md`.

## Summary

- Live ISL maps/sets/union maps kept in scop-local `IslCtxOwner` lifetime
- `IslObjectOwner.h`: `OwnedIslMap`, `OwnedIslSet`, `OwnedIslUnionMap`
- JSON `isl_evidence_summary` with live counts + text reparse fallback counters
- `resolveAccessRelationMap` / live schedule map preferred in WAW, footprint, flow cross-check

## Tests

`test/polyhedral_synthetic/live_isl_*.mlir`
