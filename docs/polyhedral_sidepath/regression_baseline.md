# Polyhedral Sidepath Regression Baseline

Run from `Stream-HLS/`:

```bash
./scripts/run_polyhedral_sidepath.sh synthetic
./scripts/run_polyhedral_sidepath.sh gesummv
./scripts/run_polyhedral_sidepath.sh gemm
./scripts/run_polyhedral_sidepath.sh all
```

JSON baseline sweep:

```bash
./scripts/run_polyhedral_sidepath_baseline.sh synthetic
./scripts/run_polyhedral_sidepath_baseline.sh selected
./scripts/run_polyhedral_sidepath_baseline.sh all
```

Pass flags (via script):

```text
format=json compute-deps dump-dataflow-graph dump-partition-opportunities dump-hls-prep-plan
```

JSON schema version: `1`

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

## Baseline summary (selected sweep, commit `2a19e92`+)

Captured via `run_polyhedral_sidepath_baseline.sh selected` on branch
`polyhedral-isl-mvp` after Round 12 JSON schema stabilization.

| kernel | status | stmt | node | edge | exact | fifo_yes | fifo_maybe | fifo_no | reduction | partial_sum | split_pc | isolate_reduction | broadcast | avoid | readiness | unsupported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw_producer_consumer | ok | 2 | 2 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | ready | 0 |
| shared | ok | 2 | 2 | 1 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | partial | 0 |
| waw_two_writes | ok | 2 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | experimental | 0 |
| war_read_write | ok | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | ready | 0 |
| accumulator | ok | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | ready | 0 |
| muladd_accumulator | ok | 1 | 1 | 2 | 2 | 0 | 1 | 1 | 1 | 1 | 0 | 1 | 0 | 0 | experimental | 0 |
| init_update_final | ok | 3 | 3 | 3 | 2 | 0 | 1 | 2 | 1 | 0 | 0 | 1 | 0 | 3 | experimental | 0 |
| non_reduction_same_memref | ok | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | ready | 0 |
| guarded_accumulator | ok | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1 | 0 | 0 | ready | 0 |
| gesummv | ok | 4 | 4 | 9 | 8 | 0 | 5 | 4 | 2 | 0 | 2 | 2 | 1 | 0 | experimental | 0 |
| gemm | ok | 3 | 3 | 4 | 4 | 0 | 2 | 2 | 1 | 0 | 1 | 1 | 0 | 0 | experimental | 0 |
| atax | ok | 5 | 5 | 9 | 8 | 0 | 5 | 4 | 2 | 1 | 2 | 2 | 1 | 0 | experimental | 0 |
| bicg | ok | 4 | 4 | 4 | 4 | 0 | 2 | 2 | 2 | 2 | 0 | 2 | 0 | 0 | experimental | 0 |
| mvt | ok | 4 | 4 | 6 | 6 | 0 | 3 | 3 | 2 | 2 | 1 | 2 | 0 | 0 | experimental | 0 |
| k2mm | ok | 5 | 5 | 8 | 8 | 0 | 4 | 4 | 2 | 0 | 2 | 2 | 0 | 0 | experimental | 0 |
| k3mm | ok | 6 | 6 | 10 | 10 | 0 | 5 | 5 | 3 | 1 | 2 | 3 | 0 | 0 | experimental | 0 |

Missing in workspace (recorded as `missing` by `all` mode):

```text
syrk syr2k gemver jacobi-1d jacobi-2d doitgen
```

Full JSON sidecars are written to `/tmp/streamhls_polyhedral_sidepath_baseline/json`
and are not committed.
