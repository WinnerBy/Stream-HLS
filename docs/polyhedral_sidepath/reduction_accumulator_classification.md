# Reduction and Accumulator Classification (Repo Summary)

Source: workspace `analysis_docs/35_polyhedral_reduction_accumulator_classification.md`

## Enable

```text
-streamhls-dump-polyhedral-info='compute-deps=true dump-dataflow-graph=true'
```

Reduction diagnostics run when PDFG is enabled.

## Output

```text
reductions:
  - reduction_id, node_id, stmt_ids, memref, kind, completeness, op_kind
    read/write access instances, dependence/distance/update/init/final summaries
    guarded_final_write, waw_hazard, war_hazard, unsupported, reason
```

PDFG nodes gain `reduction_ids`, `reduction_kind`, `reduction_reason`.

## Kinds

```text
same_memref_read_write | read_modify_write | loop_carried_accumulator
init_update_final_candidate | private_scalar_candidate
partial_sum_stream_candidate | unknown_reduction
```

## PDFG features

```text
reduction_candidate_count, read_modify_write_count,
loop_carried_accumulator_count, init_update_final_candidate_count,
partial_sum_stream_candidate_count, private_scalar_candidate_count,
unknown_reduction_count
```

Accumulator edges are not classified as direct FIFO `yes`.

Default pipeline and HLS C emit unchanged.

Round 10: partition opportunity recommendations and `polyhedral_dse_features`
export via `dump-partition-opportunities`. See
`partition_opportunities_and_dse_export.md`.

Round 11: reduction and partial-sum candidates feed optional HLS prep hints under
`dump-hls-prep-plan`. See `pdfg_comparison_and_hls_prep.md`.

Round 13 audit: reduction never reaches `complete`; classification is not transform
legality. See `polyhedral_core_audit.md`.
