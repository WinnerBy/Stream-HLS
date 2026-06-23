# ProducerConsumerProof and MemoryPlan (Round 30)

Mirror of workspace `analysis_docs/59_producer_consumer_proof_and_memory_plan.md`.

## Summary

- **ProducerConsumerProof**: RAW dependence facts → pair-level ordered relation (`dep ∩ schedule_lex_lt`), distance class, WAW/WAR/reduction/banking blockers, evidence refs. Does **not** prove streamability.
- **MemoryPlan**: per-memref advisory aggregation (footprints, banking, partition, hazards).
- JSON blocks: `producer_consumer_proofs`, `producer_consumer_summary`, `memory_plans`, `memory_plan_summary`.
- Wired in `finalizePolyhedralEvidenceCore()` after WAW/reduction/banking enrichment.

## Files

```text
include/streamhls/Analysis/Polyhedral/PolyhedralProducerConsumerProof.h
include/streamhls/Analysis/Polyhedral/PolyhedralMemoryPlan.h
lib/Analysis/Polyhedral/PolyhedralProducerConsumerProof.cpp
lib/Analysis/Polyhedral/PolyhedralMemoryPlan.cpp
PolyhedralScop: producerConsumerProofs, producerConsumerSummary, memoryPlans, memoryPlanSummary
PolyhedralDump: JSON dump for new blocks
test/polyhedral_synthetic/producer_consumer_*.mlir, memory_plan_basic.mlir
```

## Readiness

| Flag | Round 30 rule |
|------|----------------|
| `ready_for_producer_consumer_proof` | schema + proofs built |
| `ready_for_memory_plan` | schema + plans with footprints |
| `ready_for_hls_stream_plan` | false (token/predicate pending) |
| `ready_for_hls_memory_plan` | false (reuse buffer pending) |
| `ready_for_hls_emit_bridge` | false unless both stream + memory plan ready |

## Tests

See baseline script entries: `producer_consumer_basic_raw`, `producer_consumer_missing_pair_order`, `producer_consumer_waw_blocker`, `memory_plan_basic`.
