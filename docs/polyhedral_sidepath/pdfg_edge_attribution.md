# PDFG Edge Attribution and FIFO Estimates (Repo Summary)

Source: workspace `analysis_docs/34_pdfg_edge_attribution_and_fifo_estimates.md`

## Enable

Same as PDFG Round 7:

```text
-streamhls-dump-polyhedral-info='compute-deps=true dump-dataflow-graph=true'
```

## New Edge Fields

```text
attribution:
  status: exact | ambiguous | unattributed | not_applicable
  memrefs: [...]
  producer_access_instances: [...]
  consumer_access_instances: [...]
  reason: ...

distance:
  kind: same_iteration | constant | symbolic | unknown | unavailable
  summary: ...
  schedule_delta: ...

fifo:
  candidate: yes | maybe | no | unknown
  estimated_depth: ...
  reason: ...
```

## Attribution Rules

- RAW: src write instances ∩ dst read instances by memref.
- WAR: src read instances ∩ dst write instances (experimental).
- Memory reuse: `not_applicable`.

## WAW

- Full WAW ISL flow remains deferred (hang avoidance).
- Multi-writer memref hazard candidates recorded in warnings/features.
- `computeWawDependenceAlternative`: stub only.

## New Feature Counts

```text
exact_attributed_edge_count
ambiguous_attributed_edge_count
unattributed_edge_count
fifo_candidate_count
maybe_fifo_candidate_count
non_fifo_candidate_count
waw_hazard_candidate_count
multi_writer_memref_count
```

Default pipeline and HLS C emit unchanged.

Round 9: accumulator self-edges use `fifo_candidate=no/maybe` with explicit
reduction reasons. See `reduction_accumulator_classification.md`.

Round 11: attributed FIFO edges become optional `fifo` HLS prep hints under
`dump-hls-prep-plan`. See `pdfg_comparison_and_hls_prep.md`.

Round 12: FIFO counts are exported in stable JSON `fifo_summary` blocks. See
`json_sidecar_and_baseline.md`.

Round 13 audit: distance uses `source=text_fallback`; fifo `yes` depth `"1"` is
heuristic. See `polyhedral_core_audit.md`.

Round 14: ISL constraint extraction (`isl_reparsed`) replaces text for most RAW
edges; see `isl_backed_dependence_distance.md`.

Round 15: structured dependence facts with owned maps; distance `source=isl`. See
`structured_isl_dependence_edges.md`.
