# Partition Opportunities and DSE Export (Repo Summary)

Source: workspace `analysis_docs/36_polyhedral_partition_opportunities_and_dse_export.md`

## Enable

```text
-streamhls-dump-polyhedral-info='compute-deps dump-dataflow-graph dump-partition-opportunities'
```

`dump-partition-opportunities` implicitly builds PDFG + reduction diagnostics.

## Output

```text
partition_opportunities:
  - id, recommendation, confidence, nodes, edges, memrefs, reductions
    reason, evidence, hazard/coverage flags

polyhedral_dse_features:
  kernel, source_kind, validation_mode, coverage_complete
  stmt/access/node/edge counts
  attribution + fifo + reduction + fanout + waw counts
  partition_opportunity_counts { split_producer_consumer, ... }
  unsupported_reason_histogram
```

## Recommendations

`keep_fused`, `split_producer_consumer`, `isolate_reduction`, `broadcast_fanout`,
`memory_backed_edge`, `avoid_partition`, `unknown`

## Regression

```bash
./scripts/run_polyhedral_sidepath.sh synthetic
./scripts/run_polyhedral_sidepath.sh gesummv
./scripts/run_polyhedral_sidepath.sh gemm
./scripts/run_polyhedral_sidepath.sh all
```

Default pipeline and HLS C emit unchanged.

Round 12: partition/DSE counts are exported in stable JSON `partition_summary`
blocks for baseline regression. See `json_sidecar_and_baseline.md`.

Round 11: partition opportunities now feed optional `hls_preparation` hints
(`node_partition`, `reduction`, `broadcast`, `memory_backed`, `avoid_partition`)
under `dump-hls-prep-plan`. See `pdfg_comparison_and_hls_prep.md`.

Round 13 audit: partition `high` downgraded when `distanceSource=text_fallback`.
See `polyhedral_core_audit.md`.

Round 21: per-memref array banking diagnostics feed additional partition
opportunities with banking evidence. See `array_banking_legality_diagnostics.md`.
