# Stream-HLS Polyhedral Sidepath Docs

These files mirror the workspace research docs for branch/fork tracking.

Full research archive:

```text
<workspace-root>/analysis_docs/
```

Current branch:

```text
polyhedral-isl-mvp
```

Files:

| File | Source |
| --- | --- |
| `implementation_spec.md` | `analysis_docs/24_polyhedral_mvp_implementation_spec.md` |
| `statement_strategy.md` | `analysis_docs/27_statement_model_strategy_for_streamhls_polyhedral.md` |
| `statement_model_design.md` | `analysis_docs/28_polyhedral_statement_model_design.md` |
| `isl_backed_scop_plan.md` | `analysis_docs/29_isl_backed_polyhedral_scop_plan.md` |
| `access_instance_model.md` | per-statement access instances (Round 5) |
| `dependence_diagnostics.md` | coverage-aware RAW/WAR/WAW (Round 6) |
| `polyhedral_dataflow_graph.md` | PDFG and streamability diagnostics (Round 7) |
| `pdfg_edge_attribution.md` | edge attribution, distance, FIFO estimates (Round 8) |
| `reduction_accumulator_classification.md` | reduction/accumulator diagnostics (Round 9) |
| `partition_opportunities_and_dse_export.md` | partition opportunities + DSE export (Round 10) |
| `pdfg_comparison_and_hls_prep.md` | PDFG vs Stream-HLS/codo comparison + HLS prep (Round 11) |
| `json_sidecar_and_baseline.md` | JSON sidecar schema v1 + baseline sweep (Round 12) |
| `polyhedral_core_audit.md` | core audit + ISL/gap analysis (Round 13) |
| `isl_backed_dependence_distance.md` | ISL distance extraction (Round 14) |
| `structured_isl_dependence_edges.md` | structured ISL dependence facts (Round 15) |
| `access_footprint_and_overlap_diagnostics.md` | ISL footprint/overlap + WAW/fanout refinement (Round 16) |
| `multidimensional_access_relation_correction.md` | 2D access relation ISL column-order fix (Round 17) |
| `guard_to_domain_conversion.md` | affine.if guard-to-domain status + footprint enablement (Round 18) |
| `schedule_filtered_waw_and_symbolic_distance.md` | schedule-filtered WAW + symbolic distance (Round 19) |
| `reduction_legality_diagnostics.md` | reduction legality evidence + isolation planning (Round 20) |
| `array_banking_legality_diagnostics.md` | array banking legality diagnostics (Round 21) |
| `polyhedral_capability_audit_against_polymer_polly.md` | Polymer/Polly/ISL capability audit (Round 22) |
| `original_isl_schedule_tree_and_waw_closure.md` | Original `isl_schedule` tree + schedule-backed WAW (Round 23) |
| `original_schedule_semantics_validation.md` | Schedule dimension order audit + trust gating (Round 24) |
| `mixed_regular_schedule_tree_construction.md` | Mixed-regular loop-tree schedule builder (Round 25) |
| `safe_flow_based_waw_diagnostics.md` | Guarded StrictWAW flow WAW experiment (Round 26) |
| `live_isl_evidence_plumbing.md` | Live ISL ownership + fallback counters (Round 27) |
| `polyhedral_evidence_core_consolidation.md` | Evidence core taxonomy + pair trust + readiness (Round 28) |
| `polyhedral_capability_reaudit_for_architecture.md` | Capability reaudit + kernel readiness (Round 29) |
| `polyhedral_centric_hls_architecture.md` | Polyhedral-centric HLS middle-end design (Round 29) |
| `producer_consumer_proof_and_memory_plan.md` | ProducerConsumerProof + MemoryPlan foundation (Round 30) |
| `reduction_diagnostics.md` | index: Round 9 detection + Round 20 legality |
| `hls_preparation_plan.md` | HLS prep hints including reduction legality (Round 20) |
| `regression_baseline.md` | sidepath regression summary expectations |
| `validation_pipeline.md` | input-linalg → affine prep + dump commands |
| `sidepath_manifest.md` | `analysis_docs/26_polyhedral_mvp_sidepath_file_manifest.md` |

Default pipeline impact:

```text
none unless streamhls-dump-polyhedral-info is explicitly invoked
```

HLS C impact:

```text
none
```
