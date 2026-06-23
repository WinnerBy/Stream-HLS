# Array Banking Legality Diagnostics (Round 21)

Workspace reference: `analysis_docs/47_array_banking_legality_diagnostics.md`

## Summary

Per-memref array banking diagnostics combine footprint overlap, WAW diagnostics, guard status, fanout classification, and reduction legality into conservative banking legality status.

## Status enum

```text
bankable | maybe_bankable | blocked | unknown
```

## JSON (schema v1 compatible)

Section `array_banking_diagnostics.candidates[]` with optional fields; summary in `array_banking_summary`.

## Integration

- PDFG/DSE feature counters for banking counts
- Partition opportunities reference banking evidence
- HLS prep `array_banking` hints

## Boundaries

Diagnostics only. No memory partition transformation or HLS pragma generation.

Round 28: banking diagnostics add `proof_status_v2` and `evidence_refs`. See `polyhedral_evidence_core_consolidation.md`.
