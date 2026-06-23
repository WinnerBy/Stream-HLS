# Polyhedral Dataflow Graph (Repo Summary)

Source: workspace `analysis_docs/33_polyhedral_dataflow_graph_and_streamability.md`
Round 8 extensions: `pdfg_edge_attribution.md` / `34_pdfg_edge_attribution_and_fifo_estimates.md`
Round 9 extensions: `reduction_accumulator_classification.md` / `35_polyhedral_reduction_accumulator_classification.md`

## Enable

```text
-streamhls-dump-polyhedral-info='compute-deps=true dump-dataflow-graph=true'
```

`dump-dataflow-graph` is default-off and diagnostics-only.

## Model

Round 7 builds:

```text
one PolyhedralStmt -> one PDFG node
RAW/WAR dependence tuple pairs -> PDFG edges
same-memref reuse/fanout -> memory_reuse edges
WAW deferred -> hazard warnings
```

Round 8 adds per-edge attribution, distance summary, and FIFO estimates.

Round 9 adds structured reduction/accumulator classification and PDFG node
`reduction_ids` / `reduction_kind` fields.

## Node Fields

```text
node_id, stmt_ids, read_memrefs, write_memrefs, loop_depth,
guarded, symbolic, incomplete_coverage, reduction_candidate,
reduction_ids, reduction_kind, reduction_reason,
domain, schedule, op_summary
```

Reduction candidate is conservative: a node reads and writes the same memref.

## Edge Fields

```text
edge_id, src, dst, memref, kind, relation, completeness,
attribution {status, memrefs, producer/consumer instances, reason},
distance {kind, summary, schedule_delta},
streamability {classification, reason},
fifo {candidate, estimated_depth, reason},
producer_count, consumer_count, requires_broadcast
```

## Feature Summary

```text
node_count, edge_count, raw/war/waw/memory_reuse counts,
streamable/maybe/non-streamable/unknown counts,
exact/ambiguous/unattributed attribution counts,
fifo_candidate/maybe/non_fifo counts,
waw_hazard_candidate_count, multi_writer_memref_count,
memref/input/output/temp counts,
reduction_candidate_count, read_modify_write_count,
loop_carried_accumulator_count, init_update_final_candidate_count,
partial_sum_stream_candidate_count, private_scalar_candidate_count,
unknown_reduction_count,
max_loop_depth, coverage_complete, fanout_edge_count,
estimated_fifo_edge_count, unsupported_reasons
```

## Current Status

- RAW edges: from complete ISL flow diagnostics when `compute-deps` is enabled.
- WAR edges: experimental metadata with instance-based attribution.
- WAW: deferred; multi-writer memrefs produce hazard warnings and downgrade FIFO/streamability.
- Streamability: uses attribution + distance + WAW hazards.
- FIFO: diagnostic `yes/maybe/no/unknown`; accumulator edges not direct `yes`.
- Reduction: `reductions:` dump section with kind/op/completeness (Round 9).

Default pipeline and HLS C emit unchanged.

Round 11: PDFG facts feed `hls_preparation` hints and the Stream-HLS/codo
comparison document. See `pdfg_comparison_and_hls_prep.md`.

Round 13 audit: streamability/FIFO are diagnostic heuristics over text-parsed
distance; see `polyhedral_core_audit.md`.

Round 14: distance from ISL equality constraints (`isl_reparsed`); gates require
ISL-backed distance for `streamable` / `fifo yes`.

Round 15: PDFG edges link `dependenceFactId`; distance uses owned flow maps
(`source=isl`). See `structured_isl_dependence_edges.md`.

Round 24: `producer_consumer_order_class` trusts schedule tree only when
`schedule_semantics_class` is faithful; else
`unknown_due_to_untrusted_schedule`. See `original_schedule_semantics_validation.md`.

Round 25: `faithful_mixed_regular_nest` included in faithful schedule classes.

Round 28: PDFG edges gain `evidence_refs`, `proof_status_v2`, `schedule_trust_id`, `live_relation_available`. See `polyhedral_evidence_core_consolidation.md`.
