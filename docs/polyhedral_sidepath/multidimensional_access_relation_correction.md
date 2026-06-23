# Multidimensional Access Relation Correction (Round 17)

Fix ISL map column reordering: MLIR `[domain|range]` → ISL `[range|domain]` before `isl_basic_map_from_constraint_matrices`.

See workspace `analysis_docs/43_multidimensional_access_relation_correction.md`.

Synthetics: `access_2d_column_slices`, `access_2d_row_slices`, `access_2d_shifted_column`, `access_2d_diagonal`.

Default pipeline / HLS C unchanged.
