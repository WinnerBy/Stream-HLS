# Polyhedral Capability Reaudit for Architecture

Round 29. Full audit: workspace `analysis_docs/55_polyhedral_capability_reaudit_for_architecture.md`.

## Key conclusions

- Polyhedral evidence is **architecture-grade** but **not HLS-emit-ready** alone.
- `RAWMust` = dependence existence, not streaming legality.
- `schedule_trust_facts` are global projections; pair `orderedRelation` missing.
- Old PDFG is **not** suitable as future core graph; fields are reusable as hints.
- Selected kernels: `ready_for_pdfg_v2=true`, `ready_for_hls_emit_bridge=false`.

## Helper

```bash
python3 scripts/audit_polyhedral_kernel_readiness.py /path/to/json
```
