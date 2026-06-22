#!/usr/bin/env bash
# Lightweight polyhedral sidepath validation (no HLS synthesis).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKSPACE_ROOT="$(cd "${REPO_ROOT}/.." && pwd)"

BENCH="${1:-gesummv}"
OPT="${STREAMHLS_OPT:-${REPO_ROOT}/build/bin/streamhls-opt}"
PRJ="${WORKSPACE_ROOT}/tests/streamhls_900_polybench_200MHz/${BENCH}_900/${BENCH}"
INPUT="${PRJ}/mlir/input/${BENCH}.mlir"

if [[ ! -x "${OPT}" ]]; then
  echo "streamhls-opt not found at ${OPT}" >&2
  echo "Build with -DSTREAMHLS_ENABLE_POLYHEDRAL=ON" >&2
  exit 1
fi

if [[ ! -f "${INPUT}" ]]; then
  echo "input MLIR not found: ${INPUT}" >&2
  exit 1
fi

echo "== polyhedral sidepath: ${BENCH} (input-linalg) =="
"${OPT}" "${INPUT}" \
  -streamhls-base-kernel-pipeline='top-func=forward debug-point=4' \
  -streamhls-dump-polyhedral-info="source-kind=input-linalg prep-pipeline=streamhls-base-kernel-pipeline(debug-point=4) prep-pass-count=18 validation-mode=primary-frontend"

KERNEL="${PRJ}/mlir/kernel/${BENCH}.mlir"
if [[ -f "${KERNEL}" ]]; then
  echo ""
  echo "== kernel-affine compatibility: ${BENCH} =="
  "${OPT}" "${KERNEL}" \
    -streamhls-dump-polyhedral-info='source-kind=kernel-affine validation-mode=kernel-compatibility'
fi
