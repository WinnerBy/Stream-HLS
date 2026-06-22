# Polyhedral Sidepath Regression Baseline (Round 10)

Run from `Stream-HLS/`:

```bash
./scripts/run_polyhedral_sidepath.sh synthetic
./scripts/run_polyhedral_sidepath.sh gesummv
./scripts/run_polyhedral_sidepath.sh gemm
./scripts/run_polyhedral_sidepath.sh all
```

Pass flags (via script):

```text
compute-deps dump-dataflow-graph dump-partition-opportunities dump-hls-prep-plan
```

## Expected patterns (representative)

| Case | Expected recommendation |
| --- | --- |
| raw_producer_consumer | split_producer_consumer (high/medium) |
| accumulator | isolate_reduction + keep_fused |
| muladd_accumulator | isolate_reduction (partial_sum) |
| init_update_final | isolate_reduction (medium) |
| shared | broadcast_fanout |
| waw_two_writes | avoid_partition |
| gesummv/gemm | mix of isolate_reduction, memory_backed, split |

Script prints key `polyhedral_dse_features`, `partition_opportunity_counts`, and
`hls_preparation` lines only (no large dump files committed).
