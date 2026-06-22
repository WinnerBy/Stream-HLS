# ISL-Backed Dependence Distance

Round 14 replaces text-only distance parsing with ISL equality constraint extraction.

Full design: `<workspace-root>/analysis_docs/40_isl_backed_dependence_distance.md`

## Summary

- **Primary path:** `isl_map_read_from_str` → `isl_basic_map_foreach_constraint` → per-dim constant (`source=isl_reparsed`)
- **Fallback:** legacy text parser (`source=text_fallback`) — cannot justify `fifo=yes` or `streamable`
- **JSON:** `distance.vector[]`, `complete_constant`, `isl_backed`, feature counters

## Synthetic tests

```text
distance_constant_offset.mlir
distance_2d_constant.mlir
distance_unknown.mlir
```

## Validation

```bash
./scripts/run_polyhedral_sidepath_baseline.sh synthetic
./scripts/run_polyhedral_sidepath_baseline.sh selected
```

Default pipeline and HLS C emit: unchanged.

Round 15: JSON may include `dependence_facts` and edge `dependence_fact_id` when
`compute-deps` is enabled. Distance `source=isl` when fact map is available.
