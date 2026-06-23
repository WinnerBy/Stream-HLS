# Sidepath Manifest (Repo Summary)

Source: workspace `analysis_docs/26_polyhedral_mvp_sidepath_file_manifest.md`

## Branch

```text
polyhedral-isl-mvp
```

## Added/Updated Round 6

```text
include/streamhls/Analysis/Polyhedral/PolyhedralDependence.h
lib/Analysis/Polyhedral/PolyhedralDependence.cpp
PolyhedralScop: dependences member
PolyhedralDump: dependences human/json sections
test/polyhedral_synthetic/raw_producer_consumer.mlir
test/polyhedral_synthetic/waw_two_writes.mlir
test/polyhedral_synthetic/war_read_write.mlir
docs/polyhedral_sidepath/dependence_diagnostics.md
analysis_docs/32_dependence_diagnostics_design.md
```

## Added/Updated Round 7

```text
include/streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h
lib/Analysis/Polyhedral/PolyhedralDataflowGraph.cpp
PolyhedralScop: dataflowGraph member
DumpPolyhedralInfo: dump-dataflow-graph option
PolyhedralDump: polyhedral_dataflow_graph human/json sections
docs/polyhedral_sidepath/polyhedral_dataflow_graph.md
analysis_docs/33_polyhedral_dataflow_graph_and_streamability.md
```

## Added/Updated Round 8

```text
include/streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h (attribution/distance/fifo enums)
lib/Analysis/Polyhedral/PolyhedralDataflowGraph.cpp (RAW/WAR attribution, distance, FIFO, WAW hazard)
lib/Analysis/Polyhedral/PolyhedralDump.cpp (extended edge/features dump)
docs/polyhedral_sidepath/pdfg_edge_attribution.md
analysis_docs/34_pdfg_edge_attribution_and_fifo_estimates.md
```

## Added/Updated Round 9

```text
include/streamhls/Analysis/Polyhedral/PolyhedralReduction.h
lib/Analysis/Polyhedral/PolyhedralReduction.cpp
PolyhedralScop: reductions member
PolyhedralDump: reductions human/json sections
test/polyhedral_synthetic/accumulator.mlir
test/polyhedral_synthetic/muladd_accumulator.mlir
test/polyhedral_synthetic/init_update_final.mlir
test/polyhedral_synthetic/non_reduction_same_memref.mlir
test/polyhedral_synthetic/guarded_accumulator.mlir
docs/polyhedral_sidepath/reduction_accumulator_classification.md
analysis_docs/35_polyhedral_reduction_accumulator_classification.md
```

## Added/Updated Round 10

```text
include/streamhls/Analysis/Polyhedral/PolyhedralPartition.h
lib/Analysis/Polyhedral/PolyhedralPartition.cpp
Passes.td: dump-partition-opportunities
PolyhedralDump: partition_opportunities + polyhedral_dse_features
scripts/run_polyhedral_sidepath.sh
docs/polyhedral_sidepath/partition_opportunities_and_dse_export.md
docs/polyhedral_sidepath/regression_baseline.md
analysis_docs/36_polyhedral_partition_opportunities_and_dse_export.md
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

## Added/Updated Round 11

```text
include/streamhls/Analysis/Polyhedral/PolyhedralHlsPrep.h
lib/Analysis/Polyhedral/PolyhedralHlsPrep.cpp
PolyhedralScop: hlsPrepPlan
Passes.td / DumpPolyhedralInfo.cpp: dump-hls-prep-plan option
PolyhedralScopBuilder.cpp: build HLS prep plan only when explicitly requested
PolyhedralDump.cpp: hls_preparation human/json section
docs/polyhedral_sidepath/pdfg_comparison_and_hls_prep.md
analysis_docs/37_pdfg_streamhls_codo_comparison_and_hls_prep.md
```

Default pipeline and HLS C emit unchanged.

## Added/Updated Round 12

```text
include/streamhls/Analysis/Polyhedral/PolyhedralDump.h (schema_version constant)
lib/Analysis/Polyhedral/PolyhedralDump.cpp (stable summary blocks)
Passes.td / DumpPolyhedralInfo.cpp: sidecar-output option
scripts/run_polyhedral_sidepath_baseline.sh
docs/polyhedral_sidepath/json_sidecar_and_baseline.md
docs/polyhedral_sidepath/regression_baseline.md (summary table)
analysis_docs/38_json_sidecar_and_polybench_baseline.md
```

JSON sidecar schema v1 and PolyBench baseline sweep. Default pipeline and HLS C
unchanged.

## Added/Updated Round 13

```text
analysis_docs/39_polyhedral_core_audit_and_gap_analysis.md
docs/polyhedral_sidepath/polyhedral_core_audit.md
PolyhedralScop.h: localsSupported/guardedAccessSupported defaults
PolyhedralDataflowGraph.h/cpp: distanceSource=text_fallback
PolyhedralPartition.cpp: partition high gated on ISL distance
PolyhedralHlsPrep.cpp: json_sidecar hint partial/medium
IslConversion.cpp: computeFlowSmoke empty vs succeeded
PolyhedralDump.cpp: distance.source in edge JSON
Cross-updates to sidepath topic docs (audit disclaimers)
```

Polyhedral core audit and capability gap analysis. Default pipeline and HLS C
unchanged.

## Added/Updated Round 14

```text
include/streamhls/Analysis/Polyhedral/PolyhedralDependenceDistance.h
lib/Analysis/Polyhedral/PolyhedralDependenceDistance.cpp
PolyhedralDataflowGraph: structured distance vector + ISL gates
PolyhedralDump: distance.vector JSON/human + feature counters
test/polyhedral_synthetic/distance_*.mlir
scripts/run_polyhedral_sidepath*.sh (new synthetics)
docs/polyhedral_sidepath/isl_backed_dependence_distance.md
analysis_docs/40_isl_backed_dependence_distance.md
```

ISL-backed dependence distance extraction. Default pipeline and HLS C unchanged.

## Added/Updated Round 15

```text
include/streamhls/Analysis/Polyhedral/PolyhedralDependenceFact.h
lib/Analysis/Polyhedral/PolyhedralDependenceFact.cpp
PolyhedralScop: dependenceFacts vector
PolyhedralDependence: build facts from flow union_map
PolyhedralDataflowGraph: dependenceFactId, addDependenceEdgesFromFacts
PolyhedralDependenceDistance: computeDependenceDistanceFromMap
PolyhedralDump: dependence_facts section, edge dependence_fact_id
docs/polyhedral_sidepath/structured_isl_dependence_edges.md
analysis_docs/41_structured_isl_dependence_edges.md
```

Structured ISL dependence facts into PDFG. Default pipeline and HLS C unchanged.

## Added/Updated Round 16

```text
include/streamhls/Analysis/Polyhedral/PolyhedralAccessFootprint.h
lib/Analysis/Polyhedral/PolyhedralAccessFootprint.cpp
PolyhedralScop: accessFootprints, footprintOverlaps, footprintDiagnostics
PolyhedralDataflowGraph: WAW/fanout footprint refinement, feature counters
PolyhedralDump: access_footprints, footprint_overlaps JSON sections
test/polyhedral_synthetic: disjoint_writes, overlapping_writes,
  broadcast_equal_reads, partitioned_reads, footprint_unknown
docs/polyhedral_sidepath/access_footprint_and_overlap_diagnostics.md
analysis_docs/42_access_footprint_and_overlap_diagnostics.md
```

ISL access footprint and overlap diagnostics. Default pipeline and HLS C unchanged.

## Added/Updated Round 17

```text
lib/Analysis/Polyhedral/IslConversion.cpp: createIslMapConstraintRows
include/streamhls/Analysis/Polyhedral/IslConversion.h: validateAccessRelationIslMap
PolyhedralScopBuilder.cpp: memref rank validation after ISL conversion
test/polyhedral_synthetic: access_2d_column_slices, access_2d_row_slices,
  access_2d_shifted_column, access_2d_diagonal
test/polyhedral_synthetic: disjoint_writes, partitioned_reads restored to 2D
docs/polyhedral_sidepath/multidimensional_access_relation_correction.md
analysis_docs/43_multidimensional_access_relation_correction.md
```

Fix multidimensional access relation ISL conversion (domain/range column reorder). Default pipeline and HLS C unchanged.

## Added/Updated Round 18

```text
include/streamhls/Analysis/Polyhedral/PolyhedralGuardDomain.h
lib/Analysis/Polyhedral/PolyhedralGuardDomain.cpp
PolyhedralAccess.h: GuardToDomainStatus, guardToDomainReason
PolyhedralScop.h: guardToDomainConvertedCount, guardToDomainFailedCount
PolyhedralAccessFootprint.cpp: allow footprint when guard converted
PolyhedralScopBuilder.cpp: finalizeGuardToDomainForAccess + summary
PolyhedralDataflowGraph.cpp: unconverted vs converted guard edge handling
PolyhedralAnalysisUtils.cpp: scf.if → GuardKind::Unknown
PolyhedralDump.cpp: guard_to_domain status/reason/counts
test/polyhedral_synthetic: guarded_positive_index, guarded_upper_bound,
  guarded_2d_slice, guarded_disjoint_writes, guarded_unsupported
docs/polyhedral_sidepath/guard_to_domain_conversion.md
analysis_docs/44_guard_to_domain_conversion.md
```

Affine guard-to-domain conversion status and footprint enablement. Default pipeline and HLS C unchanged.

## Added/Updated Round 19

```text
include/streamhls/Analysis/Polyhedral/PolyhedralWawDiagnostics.h
lib/Analysis/Polyhedral/PolyhedralWawDiagnostics.cpp
PolyhedralDependenceDistance.cpp: symbolic ISL param distance extraction
PolyhedralDataflowGraph.cpp: WAW facts/edges, hazard refinement, symbolic FIFO gate
PolyhedralScopBuilder.cpp: footprints+WAW after compute-deps; WAW after footprints
PolyhedralDump.cpp: waw_diagnostics JSON section
test/polyhedral_synthetic: nested_affine_guards, symbol_guard,
  guarded_2d_disjoint_writes_symbol, waw_overlapping_writes_ordered,
  waw_disjoint_writes_no_relation, symbolic_distance_offset
docs/polyhedral_sidepath/schedule_filtered_waw_and_symbolic_distance.md
analysis_docs/45_schedule_filtered_waw_and_symbolic_distance.md
```

Schedule-filtered WAW diagnostics and symbolic distance classification. Default pipeline and HLS C unchanged.

## Added/Updated Round 20

```text
include/streamhls/Analysis/Polyhedral/PolyhedralReduction.h (legality status/evidence)
lib/Analysis/Polyhedral/PolyhedralReduction.cpp (classifyReductionLegality)
include/streamhls/Analysis/Polyhedral/PolyhedralScop.h (reductionLegalitySummary)
include/streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h (legality feature counters)
lib/Analysis/Polyhedral/PolyhedralPartition.cpp (legality-aware isolate_reduction)
lib/Analysis/Polyhedral/PolyhedralHlsPrep.cpp (reduction legality hints)
lib/Analysis/Polyhedral/PolyhedralDump.cpp (legality JSON/human fields)
test/polyhedral_synthetic: reduction_simple_sum, reduction_guarded_update,
  reduction_external_waw_blocker, reduction_disjoint_output_write,
  reduction_symbolic_distance
scripts/run_polyhedral_sidepath_baseline.sh (new synthetics + CSV columns)
docs/polyhedral_sidepath/reduction_legality_diagnostics.md
docs/polyhedral_sidepath/reduction_diagnostics.md
docs/polyhedral_sidepath/hls_preparation_plan.md
analysis_docs/46_reduction_legality_diagnostics.md
```

Reduction legality diagnostics combining dependence/distance/WAW/footprint/guard evidence. Default pipeline and HLS C unchanged.

## Added/Updated Round 21

```text
include/streamhls/Analysis/Polyhedral/PolyhedralArrayBanking.h
lib/Analysis/Polyhedral/PolyhedralArrayBanking.cpp
PolyhedralScop.h: arrayBankingDiagnostics, arrayBankingSummary
PolyhedralDataflowGraph.h / PolyhedralPartition.h: banking feature counters
PolyhedralPartition.cpp: banking-aware partition opportunities
PolyhedralHlsPrep.cpp: array_banking hints
PolyhedralDump.cpp: array_banking_diagnostics JSON/human
test/polyhedral_synthetic: banking_2d_column_partition, banking_2d_row_partition,
  banking_overlap_blocked, banking_guarded_partition, banking_symbolic_bounds,
  banking_reduction_interaction
scripts/run_polyhedral_sidepath_baseline.sh
docs/polyhedral_sidepath/array_banking_legality_diagnostics.md
analysis_docs/47_array_banking_legality_diagnostics.md
```

Array banking legality diagnostics. Default pipeline and HLS C unchanged.

## Added/Updated Round 22

```text
analysis_docs/48_polyhedral_capability_audit_against_polymer_polly.md
docs/polyhedral_sidepath/polyhedral_capability_audit_against_polymer_polly.md
docs/polyhedral_sidepath/polyhedral_core_audit.md (pointer update)
docs/polyhedral_sidepath/implementation_spec.md (audit pointer)
```

Read-only capability audit vs Polymer and Polly/ISL. No C++ or extern changes.

## Added/Updated Round 23

```text
PolyhedralScheduleTree.cpp / IslScheduleOwner.h
PolyhedralScop originalSchedule fields
PolyhedralWawDiagnostics isl_schedule_lex_lt closure
PolyhedralDependence resolveDependenceScheduleMap
test/polyhedral_synthetic/schedule_tree_*.mlir (5 kernels)
docs/polyhedral_sidepath/original_isl_schedule_tree_and_waw_closure.md
analysis_docs/49_original_isl_schedule_tree_and_waw_closure.md
```

Original execution `isl_schedule` tree diagnostics; schedule-backed WAW. Flow-based WAW remains disabled. Default pipeline and HLS C unchanged.

## Added/Updated Round 24

```text
PolyhedralScheduleTree.cpp (semantics validation, mapToDimension, trust gating)
PolyhedralScop scheduleSemanticsClass / scheduleDimensionOrder / scheduleFalseOrderGuard
PolyhedralWawDiagnostics / PolyhedralDataflowGraph / PolyhedralDependence trust gating
test/polyhedral_synthetic/schedule_semantics_*.mlir (4 kernels)
docs/polyhedral_sidepath/original_schedule_semantics_validation.md
analysis_docs/50_original_schedule_semantics_validation.md
```

Schedule dimension order corrected for interleaved same-loop nests; unsafe schedules marked partial/unsupported.

## Added/Updated Round 25

```text
PolyhedralScheduleTree.cpp (MLIR loop-tree schedule builder)
PolyhedralScheduleSite on PolyhedralStmt + populateScheduleSite
faithful_mixed_regular_nest semantics class
test/polyhedral_synthetic/schedule_mixed_*.mlir (4 kernels)
docs/polyhedral_sidepath/mixed_regular_schedule_tree_construction.md
analysis_docs/51_mixed_regular_schedule_tree_construction.md
```

## Added/Updated Round 26

```text
PolyhedralFlowWawDiagnostics.h/cpp (StrictWAW-style experimental flow WAW)
enable-flow-waw pass option (default off)
flow_waw_diagnostics + flow_waw_summary JSON
test/polyhedral_synthetic/flow_waw_*.mlir (4 kernels)
docs/polyhedral_sidepath/safe_flow_based_waw_diagnostics.md
analysis_docs/52_safe_flow_based_waw_diagnostics.md
```

## Added/Updated Round 27

```text
IslObjectOwner.h/cpp (OwnedIslMap/Set/UnionMap)
PolyhedralIslEvidence.h/cpp (resolveAccessRelationMap, isl_evidence_summary)
PolyhedralScop.islCtxOwner + derivedScheduleMap live object
PolyhedralAccess.islRelationMap, WAW/flow live relation maps
test/polyhedral_synthetic/live_isl_*.mlir (3 kernels)
docs/polyhedral_sidepath/live_isl_evidence_plumbing.md
analysis_docs/53_live_isl_evidence_plumbing.md
```

## Added/Updated Round 28

```text
PolyhedralEvidenceCore.h/cpp (taxonomy, schedule trust, evidence refs, proof_status_v2, readiness)
PolyhedralScop.islReadUnionMap / islWriteUnionMap live union maps
UnionBuildResult.liveUnionMap
PDFG edge evidence enrichment; memory-reuse distance fallback eliminated
schedule_trust_facts + polyhedral_evidence_readiness JSON
test/polyhedral_synthetic/evidence_core_*.mlir (4 kernels)
docs/polyhedral_sidepath/polyhedral_evidence_core_consolidation.md
analysis_docs/54_polyhedral_evidence_core_consolidation.md
```

## Added/Updated Round 29

```text
scripts/audit_polyhedral_kernel_readiness.py
PolyhedralEvidenceReadiness split flags (schema/PC/memory/HLS)
analysis_docs/55_polyhedral_capability_reaudit_for_architecture.md
analysis_docs/56_streamhls_reusable_infrastructure_audit.md
analysis_docs/57_codo_reusable_dataflow_audit.md
analysis_docs/58_polyhedral_centric_hls_architecture.md
docs/polyhedral_sidepath/polyhedral_capability_reaudit_for_architecture.md
docs/polyhedral_sidepath/polyhedral_centric_hls_architecture.md
```

## Added/Updated Round 30

```text
include/streamhls/Analysis/Polyhedral/PolyhedralProducerConsumerProof.h
include/streamhls/Analysis/Polyhedral/PolyhedralMemoryPlan.h
lib/Analysis/Polyhedral/PolyhedralProducerConsumerProof.cpp
lib/Analysis/Polyhedral/PolyhedralMemoryPlan.cpp
PolyhedralScop: producerConsumerProofs, memoryPlans + summaries
PolyhedralEvidenceCore: build PC proof + memory plan; readiness update
PolyhedralDump: producer_consumer_* + memory_plan_* JSON
test/polyhedral_synthetic/producer_consumer_*.mlir, memory_plan_basic.mlir
docs/polyhedral_sidepath/producer_consumer_proof_and_memory_plan.md
analysis_docs/59_producer_consumer_proof_and_memory_plan.md
```
