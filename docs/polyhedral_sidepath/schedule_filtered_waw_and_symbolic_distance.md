# Schedule-Filtered WAW and Symbolic Distance (Round 19)

Mirrors workspace doc: `analysis_docs/45_schedule_filtered_waw_and_symbolic_distance.md`.

## Summary

- Same-element write-write ISL intersection + lexical statement order filter
- `waw_diagnostics` JSON section with status/relation/schedule_filter
- WAW dependence facts + PDFG WAW edges
- Symbolic distance from ISL param equalities (`p0`, `p0+c`)
- Footprint-disjoint suppression integrated with schedule-filtered WAW

## JSON (schema v1 compatible)

Optional sections:

- `waw_diagnostics[]`
- `waw_diagnostics_summary` (exists/empty/unknown/schedule_filtered counts)
- PDFG distance vector `kind=symbolic`

Default pipeline and HLS C unchanged.
