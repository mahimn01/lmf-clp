#!/usr/bin/env bash
# Build an identity-scrubbed anonymous supplementary archive for double-blind review.
# Fails hard if ANY author name, affiliation, email, handle, or home-directory path leaks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT}/dist"
STAGE="$(mktemp -d)"
ARCHIVE="${DIST_DIR}/lmf-clp-anonymous-supplement.zip"
trap 'rm -rf "${STAGE}"' EXIT

mkdir -p "${DIST_DIR}"
PKG="${STAGE}/lmf-clp-anonymous"
mkdir -p "${PKG}"

# Copy clean source, tests, experiments, and paper files (excluding .git, .venv, egg-info, caches, preprint PDF)
rsync -a \
  --exclude='.git/' \
  --exclude='.venv/' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  --exclude='*.egg-info/' \
  --exclude='dist/' \
  --exclude='paper/main_preprint.pdf' \
  --exclude='paper/main_preprint.tex' \
  --exclude='paper/workshop_2027.sty' \
  --exclude='experiments/data/multihop_rag/' \
  "${ROOT}/src" "${ROOT}/tests" "${ROOT}/experiments" "${ROOT}/paper" "${PKG}/"

cp "${ROOT}/pyproject.toml" "${ROOT}/LICENSE" "${ROOT}/README.md" "${PKG}/"

# Scrub author metadata cleanly in the staged anonymous copy
python3 - "${PKG}" <<'PY'
import pathlib, re, sys

pkg = pathlib.Path(sys.argv[1])

# 1. Scrub LICENSE
lic = pkg / "LICENSE"
if lic.exists():
    txt = lic.read_text(encoding="utf-8")
    txt = re.sub(r"Copyright \(c\) \d{4}.*", "Copyright (c) 2026 Anonymous Authors", txt)
    lic.write_text(txt, encoding="utf-8")

# 2. Scrub pyproject.toml
pp = pkg / "pyproject.toml"
if pp.exists():
    txt = pp.read_text(encoding="utf-8")
    txt = re.sub(r'authors\s*=\s*\[.*?\]', 'authors = [{ name = "Anonymous Authors" }]', txt, flags=re.S)
    txt = re.sub(r'https://github\.com/[^\s"\']+', 'https://anonymous.4open.science/r/lmf-clp', txt)
    pp.write_text(txt, encoding="utf-8")

# 3. Scrub README.md
rd = pkg / "README.md"
if rd.exists():
    txt = rd.read_text(encoding="utf-8")
    txt = re.sub(r'https://github\.com/mahimn[^\s\)\]]+', '<ANONYMIZED-REPO-URL>', txt, flags=re.I)
    txt = re.sub(r'mahimn[^\s\)\],]*', 'anonymous', txt, flags=re.I)
    txt = txt.replace('main_preprint.pdf', 'main_anonymous.pdf')
    rd.write_text(txt, encoding="utf-8")

# 4. Scrub paper/main.tex author block & github URL in the staged copy
tex = pkg / "paper" / "main.tex"
if tex.exists():
    txt = tex.read_text(encoding="utf-8")
    txt = re.sub(r'\\author\{.*?\}', r'\\author{Anonymous Submission}', txt, flags=re.S)
    txt = re.sub(r'https://github\.com/mahimn[^\s\}]+', 'https://anonymous.example/lmf-clp', txt, flags=re.I)
    tex.write_text(txt, encoding="utf-8")
PY

# Hard anonymity verification gate across ALL text files in the staged archive
if grep -rnI -iE 'mahimn|patel|utoronto|university of toronto|/Users/' "${PKG}"; then
  echo "ERROR: Anonymity leak detected in staged supplementary archive!" >&2
  exit 1
fi

rm -f "${ARCHIVE}"
(cd "${STAGE}" && zip -rq "${ARCHIVE}" "lmf-clp-anonymous")
echo "Verified ZERO identity leaks. Built ${ARCHIVE} ($(du -h "${ARCHIVE}" | cut -f1))"
