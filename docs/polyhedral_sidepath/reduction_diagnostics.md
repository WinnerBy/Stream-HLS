# Reduction Diagnostics (Sidepath)

Round 9 introduced accumulator/reduction candidate detection. Round 20 adds legality classification.

## Documents

- **Candidate detection (Round 9):** `reduction_accumulator_classification.md`
- **Legality evidence (Round 20):** `reduction_legality_diagnostics.md`

## Quick reference

Detection uses PDFG read+write overlap, backward-slice RMW, self RAW edges, and init/update/final heuristics.

Legality consumes dependence facts, ISL distance, WAW diagnostics, footprints, guard status, and PDFG edges to assign `isolatable` / `maybe_isolatable` / `blocked` / `unknown`.
