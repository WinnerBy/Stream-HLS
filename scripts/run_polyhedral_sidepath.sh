#!/usr/bin/env bash
# Lightweight polyhedral sidepath validation (no HLS synthesis).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"

MODE="${1:-gesummv}"
OPT="${STREAMHLS_OPT:-${REPO_ROOT}/build/bin/streamhls-opt}"
SYN_DIR="${REPO_ROOT}/test/polyhedral_synthetic"

POLY_OPTS='compute-deps dump-dataflow-graph dump-partition-opportunities dump-hls-prep-plan'
INPUT_LINALG_OPTS="source-kind=input-linalg prep-pipeline=streamhls-base-kernel-pipeline(debug-point=4) prep-pass-count=18 validation-mode=primary-frontend ${POLY_OPTS}"

summarize_dump() {
  rg -n "partition_opportunities:|polyhedral_dse_features:|hls_preparation:|overall_readiness:|kind: node_partition|kind: fifo|kind: reduction|recommendation:|split_producer_consumer:|isolate_reduction:|broadcast_fanout:|avoid_partition:|fifo_candidate_count:" \
    || true
}

run_synthetic() {
  local name="$1"
  local file="${SYN_DIR}/${name}.mlir"
  if [[ ! -f "${file}" ]]; then
    echo "skip missing synthetic: ${file}" >&2
    return 0
  fi
  echo ""
  echo "== synthetic: ${name} =="
  "${OPT}" "${file}" \
    -streamhls-dump-polyhedral-info="${POLY_OPTS}" 2>&1 | summarize_dump
}

run_bench() {
  local bench="$1"
  local prj="${WORKSPACE_ROOT}/tests/streamhls_900_polybench_200MHz/${bench}_900/${bench}"
  local input="${prj}/mlir/input/${bench}.mlir"
  if [[ ! -f "${input}" ]]; then
    echo "input MLIR not found: ${input}" >&2
    exit 1
  fi
  echo ""
  echo "== polyhedral sidepath: ${bench} (input-linalg) =="
  "${OPT}" "${input}" \
    -streamhls-base-kernel-pipeline='top-func=forward debug-point=4' \
    -streamhls-dump-polyhedral-info="${INPUT_LINALG_OPTS}" 2>&1 | summarize_dump
}

if [[ ! -x "${OPT}" ]]; then
  echo "streamhls-opt not found at ${OPT}" >&2
  echo "Build with -DSTREAMHLS_ENABLE_POLYHEDRAL=ON" >&2
  exit 1
fi

case "${MODE}" in
  synthetic)
    for f in raw_producer_consumer distance_constant_offset distance_2d_constant \
             distance_unknown shared waw_two_writes war_read_write \
             accumulator muladd_accumulator init_update_final \
             non_reduction_same_memref guarded_accumulator; do
      run_synthetic "${f}"
    done
    ;;
  gesummv|gemm)
    run_bench "${MODE}"
    ;;
  all)
    for f in raw_producer_consumer distance_constant_offset distance_2d_constant \
             distance_unknown shared waw_two_writes war_read_write \
             accumulator muladd_accumulator init_update_final \
             non_reduction_same_memref guarded_accumulator; do
      run_synthetic "${f}"
    done
    run_bench gesummv
    run_bench gemm
    ;;
  *)
  echo "Unknown mode: ${MODE}" >&2
  echo "Usage: $0 [synthetic|gesummv|gemm|all]" >&2
  exit 1
  ;;
esac
