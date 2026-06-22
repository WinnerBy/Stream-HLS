# Dependence Diagnostics (Repo Summary)

Source: workspace `analysis_docs/32_dependence_diagnostics_design.md`

## Enable

```text
-streamhls-dump-polyhedral-info='compute-deps=true'
```

Requires `STREAMHLS_ENABLE_POLYHEDRAL=ON` build.

## Output

```text
dependences:
  enabled: true
  dependence_coverage: ...
  raw:   status / relation / warnings
  war:   status / relation / warnings  (experimental)
  waw:   status / relation / warnings  (deferred)
```

JSON dump mirrors the same structure under `"dependences"`.

Round 7 `polyhedral_dataflow_graph` consumes RAW/WAR diagnostics as edge
metadata when `dump-dataflow-graph=true`.

Round 8 uses dependence relation text for distance summary and pairs access
instances for edge memref attribution (see `pdfg_edge_attribution.md`).

Round 9 uses RAW self-edges and distance for loop-carried accumulator detection
(see `reduction_accumulator_classification.md`).

## Implementation

| File | Role |
| --- | --- |
| `PolyhedralDependence.h` | `DependenceKind`, `PolyhedralDependenceResult`, diagnostics container |
| `PolyhedralDependence.cpp` | ISL flow, coverage gate, per-kind completeness |
| `PolyhedralScop.h` | `dependences` member |
| `PolyhedralDump.cpp` | human/json sections |

## ISL APIs

```text
isl_union_access_info_from_sink
isl_union_access_info_set_must_source
isl_union_access_info_set_schedule_map
isl_union_access_info_compute_flow
isl_union_flow_get_must_dependence
```

## Status (Round 6)

| Kind | Status |
| --- | --- |
| RAW | complete when coverage complete |
| WAR | experimental partial via reversed flow |
| WAW | experimental-unavailable (ISL hang avoided) |

## Boundaries

Diagnostics only. Default pipeline and HLS C unchanged.

Round 11: dependence coverage and RAW/WAR/WAW status are readiness gates for
optional HLS prep hints. See `pdfg_comparison_and_hls_prep.md`.

Round 12: dependence coverage appears in stable JSON `dependence_summary`.

Round 13 audit: WAW remains stub; RAW/WAR use ISL `compute_flow` but PDFG distance
uses `text_fallback` string parsing. See `polyhedral_core_audit.md`.
