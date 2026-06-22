# PDFG Comparison and HLS Preparation (Repo Summary)

Source: workspace `analysis_docs/37_pdfg_streamhls_codo_comparison_and_hls_prep.md`

## Scope

Round 11 reviews Stream-HLS DFG/FIFO and codo dataflow/task/DSE paths, compares
them with PDFG, and adds optional HLS preparation plan diagnostics.

## Enable HLS Prep Dump

```text
-streamhls-dump-polyhedral-info='compute-deps dump-dataflow-graph dump-partition-opportunities dump-hls-prep-plan'
```

## HLS Prep Output

```text
hls_preparation:
  overall_readiness:
  recommended_outputs:
  strategy:
  comparison_readiness:
  hints:
    - kind: node_partition | fifo | reduction | broadcast | memory_backed | ...
```

`comparison_readiness` is intentionally `doc_only`: Stream-HLS DFG construction is
transformation-coupled and codo is reviewed read-only.

## Reviewed Stream-HLS Paths

```text
include/streamhls/Support/DFG.h
lib/Support/DFG.cpp
include/streamhls/Support/DataflowGraph.h
lib/Support/DataflowGraph.cpp
lib/Transforms/CreateDataflowFromAffine.cpp
lib/Transforms/ConvertMemRefsToFIFOs.cpp
lib/Analysis/PrintDataflowGraph.cpp
include/streamhls/Transforms/Passes.td
```

Note: `PrintDataflowGraph` constructs the legacy `DFG`, not the older
fusion-oriented `DataflowGraph` and not the polyhedral PDFG.

## Reviewed codo Paths

```text
codo/include/codo/Transforms/Passes.td
codo/include/codo/Dialect/CodoOps.td
codo/lib/Transforms/Graph/CreateDataflowFromAffine.cpp
codo/lib/Transforms/Graph/StreamDataflowTask.cpp
codo/lib/Transforms/Graph/BalanceDataflowNode.cpp
codo/lib/Transforms/Graph/ScheduleDataflowNode.cpp
codo/lib/Transforms/Graph/GraphPartition.cpp
codo/lib/Transforms/Loop/LoopLevelDSE.cpp
codo/lib/Transforms/Hardware/ArrayPartition.cpp
codo/lib/Transforms/Passes.cpp
```

Note: codo's affine dataflow, balance, schedule, and standalone array-partition
passes are useful references, but several are partially disabled or bypassed in
the current pipelines. Active partitioning is mostly early linalg/task outlining
plus later legalization/DSE.

Default pipeline and HLS C emit unchanged.

Round 12: stable JSON sidecar schema v1 and benchmark baseline sweep. See
`json_sidecar_and_baseline.md`.

Round 13 audit: `overall_readiness=ready` is planning-only; `json_sidecar` hint
is `partial`. See `polyhedral_core_audit.md`.
