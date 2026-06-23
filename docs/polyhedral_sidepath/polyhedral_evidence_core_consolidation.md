# Polyhedral Evidence Core Consolidation

Round 28. Full audit: workspace `analysis_docs/54_polyhedral_evidence_core_consolidation.md`.

## Highlights

- `PolyhedralEvidenceCore.h/cpp` — taxonomy, schedule trust, evidence refs, proof_status_v2, readiness
- Live `islReadUnionMap` / `islWriteUnionMap` on scop for RAW/WAR flow inputs
- PDFG memory-reuse edges no longer trigger distance text fallback (gesummv fallback 1→0)
- Additive JSON: `dependence_kind_v2`, `schedule_trust_facts`, `evidence_refs`, `proof_status_v2`, `polyhedral_evidence_readiness`

## Tests

```text
test/polyhedral_synthetic/evidence_core_*.mlir (4 kernels)
```

## Non-goals

No PDFG v2 refactor, no pipeline/HLS C changes, flow WAW remains default off.

> Round 29: readiness split + architecture audit. See `polyhedral_centric_hls_architecture.md`.
> Round 30: `buildProducerConsumerProofs` / `buildMemoryPlans` in `finalizePolyhedralEvidenceCore`. See `producer_consumer_proof_and_memory_plan.md`.
