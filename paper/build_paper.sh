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

EXP3_JSON="${ROOT}/experiments/results/exp2_v3_h100_bf16_results.json"
if [[ ! -f "${EXP3_JSON}" ]]; then
  echo "Error: missing ${EXP3_JSON}" >&2
  exit 1
fi

"${PY}" "${ROOT}/experiments/export_v3_macros.py"
"${PY}" "${ROOT}/experiments/make_v3_figures.py"

cd "${ROOT}/paper"
"${TECTONIC}" -X compile main_preprint.tex
"${TECTONIC}" -X compile main_anonymous.tex
echo "Built ${ROOT}/paper/main_preprint.pdf and ${ROOT}/paper/main_anonymous.pdf"
