# Polyhedral-Centric HLS Architecture

Round 29. Full design: workspace `analysis_docs/58_polyhedral_centric_hls_architecture.md`.

## Positioning

Stream-HLS branch hosts polyhedral evidence work, but the **target is a new polyhedral-centric middle-end** — not integration into existing DFG/PDFG/default pipeline.

## Recommended layers

```text
Front-end normalization (reuse Stream-HLS/codo lowering)
  → Polyhedral evidence layer (current sidepath)
  → ProducerConsumerProof layer (NEW)
  → MemoryPlan layer (NEW)
  → PolyhedralTaskGraph (NEW — not old PDFG)
  → HlsPlan (NEW)
  → Emit bridge (reuse Vivado/TAPA/codo-style emit)
```

## Core graph name

**PolyhedralTaskGraph** — not PolyhedralPDFG v2 evolution of diagnostic PDFG.

## Readiness flags (Round 29–30)

| Flag | HLS meaning |
|------|-------------|
| `ready_for_schema_graph` | Evidence taxonomy ready |
| `ready_for_producer_consumer_proof` | RAW proofs built (Round 30) |
| `ready_for_memory_plan` | Per-memref plans with footprints (Round 30) |
| `ready_for_hls_emit_bridge` | Requires stream + memory plan readiness |
| `ready_for_pdfg_v2` | Schema infra only — **not HLS-ready** |

## Round 30 status

ProducerConsumerProof + MemoryPlan implemented. See `producer_consumer_proof_and_memory_plan.md`.

## Next rounds

31: Parametric/predicate proof  
32: PolyhedralTaskGraph prototype  
33: HlsPlan emit annotation bridge  
34: Side-by-side validation

See also: `56_streamhls_reusable_infrastructure_audit.md`, `57_codo_reusable_dataflow_audit.md` (workspace).
