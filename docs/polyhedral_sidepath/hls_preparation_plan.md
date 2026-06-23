# HLS Preparation Plan (Sidepath)

See also: `pdfg_comparison_and_hls_prep.md`

## Round 20 update

HLS prep hints now include per-reduction legality diagnostics:

- hint category: `reduction`
- action: `isolatable` / `maybe_isolatable` / `blocked` / `unknown`
- reason: legality-aware text (e.g. external WAW blocker, predicate-aware finalization, symbolic param bound)

Readiness/confidence follow legality status conservatively. No IR transformation is performed.

JSON: hints appear under `hls_preparation_plan`; summary under `hls_prep_summary`.

## Round 21 update

HLS prep emits `array_banking` hints with legality status, suggested dimension, and banking reason. Reduction legality from Round 20 feeds `reduction_class` on banking diagnostics.
