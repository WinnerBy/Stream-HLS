# Polyhedral Sidepath Validation Pipeline

## Why not `mlir/kernel/*.mlir` alone?

`mlir/kernel/*.mlir` is produced late in `streamhls-kernel-pipeline` (often with
`debug-point=14`), after dataflow graphing, task creation, and
`streamhls-create-dataflow-from-affine`. That IR is useful as a **kernel-affine
compatibility** smoke test, but it is **not** the correct primary frontend input
for polyhedral analysis validation.

The correct Stream-HLS frontend input is:

```text
tests/.../mlir/input/*.mlir
```

These files are torch-mlir / linalg form (`func @forward`, tensor + linalg ops).

The polyhedral sidepath expects **affine IR** (`affine.for`, `affine.load`,
`affine.store`). Therefore validation must run a **prep prefix** before
`streamhls-dump-polyhedral-info`.

## Minimal linalg → affine prep prefix

Use the existing registered pipeline:

```text
streamhls-base-kernel-pipeline
```

with:

```text
debug-point=4
```

This stops immediately after linalg→affine conversion (see `lib/Passes.cpp`).

### Pass sequence (18 passes)

| # | Pass |
| --- | --- |
| 1 | `streamhls-remove-redundant-ops` |
| 2 | `streamhls-create-weight-bins` |
| 3 | `canonicalize` |
| 4 | `linalg-fuse-elementwise-ops` |
| 5 | `convert-tensor-to-linalg` |
| 6 | `canonicalize` |
| 7 | `empty-tensor-to-alloc-tensor` |
| 8 | `linalg-bufferize` |
| 9 | `arith-bufferize` |
| 10 | `tensor-bufferize` |
| 11 | `func-bufferize` |
| 12 | `buffer-results-to-out-params` |
| 13–14 | `canonicalize` (×2) |
| 15 | `linalg-generalize-named-ops` |
| 16 | `convert-linalg-to-affine-loops` |
| 17 | `fold-memref-alias-ops` |
| 18 | `canonicalize` |

**Note:** This is **not** “the first 4 passes”. The user guess maps to
**debug-point=4** (stop after affine conversion), which spans **18 passes**.

After this prefix the IR contains `affine.for`, `affine.load`, and
`affine.store` on `@forward`.

## Primary validation command (gesummv)

From the Stream-HLS repo root (polyhedral build required):

```bash
streamhls-opt \
  ../tests/streamhls_900_polybench_200MHz/gesummv_900/gesummv/mlir/input/gesummv.mlir \
  -streamhls-base-kernel-pipeline='top-func=forward debug-point=4' \
  -streamhls-dump-polyhedral-info='source-kind=input-linalg \
    prep-pipeline=streamhls-base-kernel-pipeline(debug-point=4) \
    prep-pass-count=18 validation-mode=primary-frontend'
```

## gemm example

```bash
streamhls-opt \
  ../tests/streamhls_900_polybench_200MHz/gemm_900/gemm/mlir/input/gemm.mlir \
  -streamhls-base-kernel-pipeline='top-func=forward debug-point=4' \
  -streamhls-dump-polyhedral-info='source-kind=input-linalg \
    prep-pipeline=streamhls-base-kernel-pipeline(debug-point=4) \
    prep-pass-count=18'
```

## Kernel compatibility smoke (secondary)

```bash
streamhls-opt \
  ../tests/streamhls_900_polybench_200MHz/gesummv_900/gesummv/mlir/kernel/gesummv.mlir \
  -streamhls-dump-polyhedral-info='source-kind=kernel-affine \
    validation-mode=compatibility'
```

Kernel MLIR may contain multiple `@forward*` functions after dataflow lowering;
statement counts differ from the input-linalg path.

## Option-on build

```bash
cmake -S . -B build -DSTREAMHLS_ENABLE_POLYHEDRAL=ON ...
ninja -C build streamhls-opt
```

Or use the helper script:

```bash
./scripts/run_polyhedral_sidepath.sh gesummv
```

Round 11: add `dump-hls-prep-plan` to include `hls_preparation` hints in the
polyhedral dump.

Round 12: use `format=json` or `sidecar-output=<path>` for stable JSON sidecar
export (`schema_version=1`).

## Synthetic sidepath tests

Under `test/polyhedral_synthetic/`:

| File | Purpose |
| --- | --- |
| `raw_producer_consumer.mlir` | RAW producer-consumer dependence |
| `waw_two_writes.mlir` | WAW write-only scop |
| `war_read_write.mlir` | WAR read-then-write |
| `simple.mlir` | constant-bound affine, real ISL unions |
| `symbol.mlir` | symbol parameter domain (`p0`) |
| `shared.mlir` | two stores sharing one load diagnostic |
| `guarded.mlir` | `affine.if` guarded access |

## Current known limits

- Locals / floordiv / mod: detected; ISL conversion returns precise
  `<unavailable: local/floordiv dims not supported: numLocals=...>`
- Complex mod/floordiv in polybench kernels may leave some access maps unavailable
- Shared loads: each statement gets its own read instance; diagnostics list all instances
- Dependence diagnostics (`--compute-deps`): RAW complete; WAR experimental; WAW deferred
- Default pipeline and HLS C emit unchanged
