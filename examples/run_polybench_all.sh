#!/usr/bin/env bash
set -uo pipefail

BENCH="polybench"
OPT=5
DSPS=900

KERNELS=(
  gemm
  k2mm
  k3mm
  gesummv
  atax
  bicg
  mvt
)

LOG_DIR="batch_logs/${BENCH}/opt${OPT}"
REPORT_DIR="reports/${BENCH}/opt${OPT}"

mkdir -p "${LOG_DIR}"
mkdir -p "${REPORT_DIR}"

FAILED=()

echo "============================================================"
echo "Batch running StreamHLS PolyBench kernels"
echo "BENCH      = ${BENCH}"
echo "OPT        = ${OPT}"
echo "DSPS       = ${DSPS}"
echo "LOG_DIR    = ${LOG_DIR}"
echo "REPORT_DIR = ${REPORT_DIR}"
echo "============================================================"

for K in "${KERNELS[@]}"; do
  echo
  echo "############################################################"
  echo "# Running kernel: ${K}"
  echo "############################################################"

  START_TIME=$(date +%s)

  python run_streamhls.py -b "${BENCH}" -k "${K}" -O"${OPT}" 2>&1 | tee "${LOG_DIR}/${K}.log"
  RET=${PIPESTATUS[0]}

  if [ "${RET}" -ne 0 ]; then
    echo "[ERROR] Kernel ${K} failed with return code ${RET}."
    FAILED+=("${K}")
    continue
  fi

  HLS_DIR="designs/${BENCH}/opt${OPT}/${K}_${DSPS}/${K}/hls"
  RPT="${HLS_DIR}/hls_${K}/solution1/syn/report/forward_csynth.rpt"

  if [ -f "${RPT}" ]; then
    cp "${RPT}" "${REPORT_DIR}/${K}_forward_csynth.rpt"
    echo "[INFO] Copied report:"
    echo "       ${RPT}"
    echo "    -> ${REPORT_DIR}/${K}_forward_csynth.rpt"
  else
    echo "[WARNING] csynth report not found for ${K}:"
    echo "          ${RPT}"
    FAILED+=("${K}:missing_report")
  fi

  END_TIME=$(date +%s)
  ELAPSED=$((END_TIME - START_TIME))

  echo "[INFO] Finished ${K} in ${ELAPSED} seconds."
done

echo
echo "============================================================"
echo "Batch finished."
echo "Reports are collected in: ${REPORT_DIR}"
echo "Logs are collected in:    ${LOG_DIR}"
echo "============================================================"

if [ "${#FAILED[@]}" -ne 0 ]; then
  echo "[WARNING] Some kernels failed or missed reports:"
  for K in "${FAILED[@]}"; do
    echo "  - ${K}"
  done
  exit 1
else
  echo "All kernels finished successfully."
fi
