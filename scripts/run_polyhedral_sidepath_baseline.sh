#!/usr/bin/env bash
# Polyhedral sidepath JSON baseline sweep (diagnostics-only, no HLS synthesis).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"

MODE="${1:-selected}"
OPT="${STREAMHLS_OPT:-${REPO_ROOT}/build/bin/streamhls-opt}"
OUT_DIR="${POLYHEDRAL_BASELINE_DIR:-/tmp/streamhls_polyhedral_sidepath_baseline}"
SYN_DIR="${REPO_ROOT}/test/polyhedral_synthetic"

POLY_OPTS='format=json compute-deps dump-dataflow-graph dump-partition-opportunities dump-hls-prep-plan'
FLOW_WAW_OPTS='format=json compute-deps enable-flow-waw dump-dataflow-graph dump-partition-opportunities dump-hls-prep-plan'
INPUT_LINALG_OPTS="source-kind=input-linalg prep-pipeline=streamhls-base-kernel-pipeline(debug-point=4) prep-pass-count=18 validation-mode=primary-frontend ${POLY_OPTS}"

SYNTHETIC_KERNELS=(
  raw_producer_consumer
  distance_constant_offset
  distance_2d_constant
  distance_unknown
  disjoint_writes
  overlapping_writes
  broadcast_equal_reads
  partitioned_reads
  footprint_unknown
  access_2d_column_slices
  access_2d_row_slices
  access_2d_shifted_column
  access_2d_diagonal
  shared
  waw_two_writes
  war_read_write
  accumulator
  muladd_accumulator
  init_update_final
  reduction_simple_sum
  reduction_guarded_update
  reduction_external_waw_blocker
  reduction_disjoint_output_write
  reduction_symbolic_distance
  banking_2d_column_partition
  banking_2d_row_partition
  banking_overlap_blocked
  banking_guarded_partition
  banking_symbolic_bounds
  banking_reduction_interaction
  non_reduction_same_memref
  guarded_accumulator
  guarded_positive_index
  guarded_upper_bound
  guarded_2d_slice
  guarded_disjoint_writes
  guarded_unsupported
  nested_affine_guards
  symbol_guard
  guarded_2d_disjoint_writes_symbol
  waw_overlapping_writes_ordered
  waw_disjoint_writes_no_relation
  symbolic_distance_offset
  schedule_tree_basic_sequence
  schedule_tree_nested_band
  waw_same_statement_schedule_tree
  waw_reverse_order_schedule_tree_empty
  producer_consumer_order_schedule_tree
  schedule_semantics_interleaved_same_loop
  schedule_semantics_nested_loop
  schedule_semantics_mixed_depth_unsupported
  schedule_semantics_false_order_guard
  schedule_mixed_stmt_inner_loop
  schedule_mixed_two_inner_loops
  schedule_mixed_sequential_loops
  schedule_mixed_unsupported_irregular
  flow_waw_disabled_default
  live_isl_no_text_reparse_basic
  live_isl_waw_maps
  live_isl_schedule_map
  evidence_core_no_text_fallback
  evidence_core_schedule_pair_trust
  evidence_core_pdfg_refs
  evidence_core_waw_refs
  producer_consumer_basic_raw
  producer_consumer_missing_pair_order
  producer_consumer_waw_blocker
  memory_plan_basic
)

FLOW_WAW_KERNELS=(
  flow_waw_simple_exists
  flow_waw_simple_empty
  flow_waw_untrusted_schedule_skip
)

SELECTED_POLYBENCH=(
  gesummv
  gemm
  atax
  bicg
  mvt
  k2mm
  k3mm
)

OPTIONAL_POLYBENCH=(
  syrk
  syr2k
  gemver
  jacobi-1d
  jacobi-2d
  doitgen
)

mkdir -p "${OUT_DIR}/json"

if [[ ! -x "${OPT}" ]]; then
  echo "streamhls-opt not found at ${OPT}" >&2
  exit 1
fi

record_status() {
  local kernel="$1"
  local status="$2"
  local notes="${3:-}"
  printf '%s,%s,%s\n' "${kernel}" "${status}" "${notes}" >> "${OUT_DIR}/status.log"
}

run_synthetic() {
  local name="$1"
  local file="${SYN_DIR}/${name}.mlir"
  local json="${OUT_DIR}/json/${name}.json"
  if [[ ! -f "${file}" ]]; then
    record_status "${name}" "missing" "synthetic file not found"
    return 0
  fi
  if "${OPT}" "${file}" \
      -streamhls-dump-polyhedral-info="${POLY_OPTS} sidecar-output=${json}" \
      >/dev/null 2>"${OUT_DIR}/${name}.log"; then
    record_status "${name}" "ok" ""
  else
    record_status "${name}" "failed" "see ${OUT_DIR}/${name}.log"
  fi
}

run_flow_waw_synthetic() {
  local name="$1"
  local file="${SYN_DIR}/${name}.mlir"
  local json="${OUT_DIR}/json/${name}.json"
  if [[ ! -f "${file}" ]]; then
    record_status "${name}" "missing" "synthetic file not found"
    return 0
  fi
  if "${OPT}" "${file}" \
      -streamhls-dump-polyhedral-info="${FLOW_WAW_OPTS} sidecar-output=${json}" \
      >/dev/null 2>"${OUT_DIR}/${name}.log"; then
    record_status "${name}" "ok" ""
  else
    record_status "${name}" "failed" "see ${OUT_DIR}/${name}.log"
  fi
}

run_polybench() {
  local bench="$1"
  local prj="${WORKSPACE_ROOT}/tests/streamhls_900_polybench_200MHz/${bench}_900/${bench}"
  local input="${prj}/mlir/input/${bench}.mlir"
  local json="${OUT_DIR}/json/${bench}.json"
  if [[ ! -f "${input}" ]]; then
    record_status "${bench}" "missing" "input MLIR not found"
    return 0
  fi
  if "${OPT}" "${input}" \
      -streamhls-base-kernel-pipeline='top-func=forward debug-point=4' \
      -streamhls-dump-polyhedral-info="${INPUT_LINALG_OPTS} sidecar-output=${json}" \
      >/dev/null 2>"${OUT_DIR}/${bench}.log"; then
    record_status "${bench}" "ok" ""
  else
    record_status "${bench}" "failed" "see ${OUT_DIR}/${bench}.log"
  fi
}

: > "${OUT_DIR}/status.log"

case "${MODE}" in
  synthetic)
    for kernel in "${SYNTHETIC_KERNELS[@]}"; do
      run_synthetic "${kernel}"
    done
    for kernel in "${FLOW_WAW_KERNELS[@]}"; do
      run_flow_waw_synthetic "${kernel}"
    done
    ;;
  selected)
    for kernel in "${SYNTHETIC_KERNELS[@]}"; do
      run_synthetic "${kernel}"
    done
    for kernel in "${FLOW_WAW_KERNELS[@]}"; do
      run_flow_waw_synthetic "${kernel}"
    done
    for bench in "${SELECTED_POLYBENCH[@]}"; do
      run_polybench "${bench}"
    done
    ;;
  all)
    for kernel in "${SYNTHETIC_KERNELS[@]}"; do
      run_synthetic "${kernel}"
    done
    for kernel in "${FLOW_WAW_KERNELS[@]}"; do
      run_flow_waw_synthetic "${kernel}"
    done
    for bench in "${SELECTED_POLYBENCH[@]}"; do
      run_polybench "${bench}"
    done
    for bench in "${OPTIONAL_POLYBENCH[@]}"; do
      run_polybench "${bench}"
    done
    ;;
  *)
    echo "Unknown mode: ${MODE}" >&2
    echo "Usage: $0 [synthetic|selected|all]" >&2
    exit 1
    ;;
esac

python3 - "${OUT_DIR}" <<'PY'
import csv
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
json_dir = out_dir / "json"
status_log = out_dir / "status.log"

status_by_kernel = {}
if status_log.exists():
    for line in status_log.read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split(",", 2)
        kernel = parts[0]
        status = parts[1] if len(parts) > 1 else "unknown"
        notes = parts[2] if len(parts) > 2 else ""
        status_by_kernel[kernel] = (status, notes)

fields = [
    "kernel", "status", "stmt_count", "access_instance_count", "node_count",
    "edge_count", "exact_edges", "fifo_yes", "fifo_maybe", "fifo_no",
    "reduction_count", "partial_sum_count", "reduction_isolatable",
    "reduction_maybe", "reduction_blocked", "reduction_waw_blockers",
    "banking_count", "banking_bankable", "banking_maybe", "banking_blocked",
    "banking_dim_inferred",
    "split_pc", "isolate_reduction",
    "broadcast_fanout", "memory_backed", "avoid_partition", "hls_prep_readiness",
    "unsupported_count", "notes",
]

rows = []
for json_path in sorted(json_dir.glob("*.json")):
    kernel = json_path.stem
    run_status, run_notes = status_by_kernel.get(kernel, ("ok", ""))
    row = {field: "" for field in fields}
    row["kernel"] = kernel
    row["status"] = run_status
    row["notes"] = run_notes
    if run_status != "ok":
        rows.append(row)
        continue
    try:
        data = json.loads(json_path.read_text())
    except json.JSONDecodeError as exc:
        row["status"] = "invalid_json"
        row["notes"] = str(exc)
        rows.append(row)
        continue

    scop = data.get("polyhedral_scop_summary", {})
    pdfg = data.get("pdfg_summary", {})
    fifo = data.get("fifo_summary", {})
    reduction = data.get("reduction_summary", {})
    banking = data.get("array_banking_summary", {})
    partition = data.get("partition_summary", {})
    hls = data.get("hls_prep_summary", {})
    unsupported = data.get("unsupported_summary", {})

    row["stmt_count"] = scop.get("statement_count", 0)
    row["access_instance_count"] = scop.get("access_instance_count", 0)
    row["node_count"] = pdfg.get("node_count", 0)
    row["edge_count"] = pdfg.get("edge_count", 0)
    row["exact_edges"] = pdfg.get("exact_attributed_edge_count", 0)
    row["fifo_yes"] = fifo.get("fifo_yes", 0)
    row["fifo_maybe"] = fifo.get("fifo_maybe", 0)
    row["fifo_no"] = fifo.get("fifo_no", 0)
    row["reduction_count"] = reduction.get("reduction_candidate_count", 0)
    row["partial_sum_count"] = reduction.get("partial_sum_stream_candidate_count", 0)
    row["reduction_isolatable"] = reduction.get("reduction_isolatable_count", 0)
    row["reduction_maybe"] = reduction.get("reduction_maybe_isolatable_count", 0)
    row["reduction_blocked"] = reduction.get("reduction_blocked_count", 0)
    row["reduction_waw_blockers"] = reduction.get("reduction_waw_blocker_count", 0)
    row["banking_count"] = banking.get("array_banking_candidate_count", 0)
    row["banking_bankable"] = banking.get("array_banking_bankable_count", 0)
    row["banking_maybe"] = banking.get("array_banking_maybe_count", 0)
    row["banking_blocked"] = banking.get("array_banking_blocked_count", 0)
    row["banking_dim_inferred"] = banking.get("array_banking_dim_inferred_count", 0)
    row["split_pc"] = partition.get("split_producer_consumer", 0)
    row["isolate_reduction"] = partition.get("isolate_reduction", 0)
    row["broadcast_fanout"] = partition.get("broadcast_fanout", 0)
    row["memory_backed"] = partition.get("memory_backed_edge", 0)
    row["avoid_partition"] = partition.get("avoid_partition", 0)
    row["hls_prep_readiness"] = hls.get("overall_readiness", "not_ready")
    row["unsupported_count"] = unsupported.get("unsupported_count", 0)
    rows.append(row)

for kernel, (status, notes) in status_by_kernel.items():
    if any(row["kernel"] == kernel for row in rows):
        continue
    rows.append({
        "kernel": kernel,
        "status": status,
        "notes": notes,
        **{field: "" for field in fields if field not in {"kernel", "status", "notes"}},
    })

rows.sort(key=lambda row: row["kernel"])

csv_path = out_dir / "summary.csv"
with csv_path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

md_path = out_dir / "summary.md"
with md_path.open("w") as handle:
    handle.write("# Polyhedral Sidepath Baseline Summary\n\n")
    handle.write("| " + " | ".join(fields) + " |\n")
    handle.write("| " + " | ".join(["---"] * len(fields)) + " |\n")
    for row in rows:
        handle.write("| " + " | ".join(str(row[field]) for field in fields) + " |\n")

print(f"Wrote {csv_path}")
print(f"Wrote {md_path}")
PY

echo ""
echo "Baseline output directory: ${OUT_DIR}"
echo "JSON sidecars: ${OUT_DIR}/json"
echo "Summary: ${OUT_DIR}/summary.csv"
echo "Summary: ${OUT_DIR}/summary.md"
