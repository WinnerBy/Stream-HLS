# Structured ISL Dependence Edges

Round 15 carries owned `isl_map` copies from dependence flow into `PolyhedralDependenceFact`; PDFG edges reference facts by id and extract distance with `source=isl`.

Full design: `<workspace-root>/analysis_docs/41_structured_isl_dependence_edges.md`

## Key points

- `PolyhedralScop::dependenceFacts` owns `OwnedIslMap` (RAII)
- PDFG `dependenceFactId` links edges to facts
- Distance: `computeDependenceDistanceFromMap` when fact map available
- Fallback: `isl_reparsed` → `text_fallback` unchanged

Default pipeline and HLS C emit: unchanged.
