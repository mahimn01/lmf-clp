#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${ROOT}/.venv/bin/python"
TECTONIC="${ROOT}/.venv/bin/tectonic"

if [[ ! -x "${TECTONIC}" ]]; then
  if command -v tectonic >/dev/null 2>&1; then
    TECTONIC="$(command -v tectonic)"
  elif [[ -x "/tmp/tectonic" ]]; then
    TECTONIC="/tmp/tectonic"
  else
    echo "Error: tectonic binary not found." >&2
    exit 1
  fi
fi

EXP2_JSON="${ROOT}/experiments/results/exp2_overhaul_results.json"
if [[ ! -f "${EXP2_JSON}" ]]; then
  EXP2_JSON="${ROOT}/experiments/results/exp2_confirmatory_s20261208.json"
fi

"${PY}" "${ROOT}/experiments/export_overhaul_macros.py" "${EXP2_JSON}" "${ROOT}/paper/stageb_metrics.tex"
"${PY}" "${ROOT}/experiments/make_overhaul_figures.py" "${EXP2_JSON}" "${ROOT}/paper/figures"

cd "${ROOT}/paper"
"${TECTONIC}" -X compile main_preprint.tex
"${TECTONIC}" -X compile main_anonymous.tex
echo "Built ${ROOT}/paper/main_preprint.pdf and ${ROOT}/paper/main_anonymous.pdf"
