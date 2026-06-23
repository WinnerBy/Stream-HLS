# Original ISL Schedule Tree and Schedule-Backed WAW (Round 23)

## Summary

Adds **original execution** `isl_schedule*` (not optimized) and schedule-backed WAW:

```text
ordered_waw = same_element ∩ isl_union_map_lex_lt_union_map(schedule, schedule)
```

## JSON fields (schema v1 compatible)

```json
"original_schedule": {
  "original_schedule_status": "available|partial|unsupported|unavailable",
  "schedule_source": "isl_schedule_tree|legacy_flat_map_fallback|unavailable",
  "original_schedule": "...",
  "derived_schedule_map": "...",
  "schedule_semantics_class": "faithful_simple_loop_nest|faithful_mixed_regular_nest|...",
  "schedule_dimension_order": "loop_dims_then_stmt_order|stmt_block_then_loop_dims|unknown",
  "schedule_false_order_guard": false,
  "flow_based_waw_enabled": false
}
```

Legacy `isl_schedule` union map fields unchanged.

## Construction

Per statement (lexical order):

```text
sequence( filter(Si) → band(domain_dims + lexical_order) )
```

Derived: `isl_schedule_get_map(originalSchedule)`.

## WAW

- Primary: `isl_schedule_lex_lt` intersection
- Fallback: lexical stmt order when schedule tree unavailable
- Flow-based WAW: **disabled** (hang risk)

## Modules

- `PolyhedralScheduleTree.cpp`, `IslScheduleOwner.h`
- `PolyhedralWawDiagnostics.cpp`, `PolyhedralDependence.cpp`

See workspace `analysis_docs/49_original_isl_schedule_tree_and_waw_closure.md` for full audit notes.

Round 28: WAW diagnostics gain `evidence_refs` and `schedule_trust_id`. See `polyhedral_evidence_core_consolidation.md`.
