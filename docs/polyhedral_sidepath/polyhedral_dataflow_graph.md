# Polyhedral Dataflow Graph (Repo Summary)

Source: workspace `analysis_docs/33_polyhedral_dataflow_graph_and_streamability.md`
Round 8 extensions: `pdfg_edge_attribution.md` / `34_pdfg_edge_attribution_and_fifo_estimates.md`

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

## Node Fields

```text
node_id, stmt_ids, read_memrefs, write_memrefs, loop_depth,
guarded, symbolic, incomplete_coverage, reduction_candidate,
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
reduction/guarded/symbolic counts,
max_loop_depth, coverage_complete, fanout_edge_count,
estimated_fifo_edge_count, unsupported_reasons
```

## Current Status

- RAW edges: from complete ISL flow diagnostics when `compute-deps` is enabled.
- WAR edges: experimental metadata with instance-based attribution.
- WAW: deferred; multi-writer memrefs produce hazard warnings and downgrade FIFO/streamability.
- Streamability: uses attribution + distance + WAW hazards.
- FIFO: diagnostic `yes/maybe/no/unknown` only; no insertion.

Default pipeline and HLS C emit unchanged.
