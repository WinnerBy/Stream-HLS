# Access Footprint and Overlap Diagnostics (Round 16)

**Branch:** `polyhedral-isl-mvp`

## Summary

- `footprint = isl_map_range(access relation)` per access instance
- Pairwise overlap via `isl_set_intersect`, `isl_set_is_equal`, `isl_set_subtract`
- WAW structural hazard suppressed when all write footprints disjoint
- Fanout refined: `broadcast_candidate`, `partitioned_read_candidate`, `fanout_maybe`
- JSON schema v1: optional `access_footprints`, `footprint_overlaps`

## Files

- `PolyhedralAccessFootprint.h/cpp`
- `PolyhedralScop::accessFootprints`, `footprintOverlaps`, `footprintDiagnostics`

## Synthetics

`disjoint_writes`, `overlapping_writes`, `broadcast_equal_reads`, `partitioned_reads`, `footprint_unknown`

Round 17 fixes 2D access relation ISL conversion (`43_multidimensional_access_relation_correction.md`).

Round 18 enables guarded footprints when `guard_to_domain=converted` (`44_guard_to_domain_conversion.md`).
