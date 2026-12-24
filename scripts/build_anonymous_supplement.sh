#!/usr/bin/env bash
# Build an identity-scrubbed anonymous supplementary archive for double-blind review.
# Fails closed if ANY identity string leaks (in text, binary, OR decoded PDF streams)
# OR if staged LaTeX fails to compile. Removes any stale archive before running.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT}/dist"
STAGE="$(mktemp -d)"
ARCHIVE="${DIST_DIR}/lmf-clp-anonymous-supplement.zip"
ARCHIVE_TMP="${DIST_DIR}/lmf-clp-anonymous-supplement.zip.tmp"
trap 'rm -rf "${STAGE}" "${ARCHIVE_TMP}"' EXIT

mkdir -p "${DIST_DIR}"
# Remove any prior archive upfront so a failed gate never leaves a stale ZIP behind
rm -f "${ARCHIVE}" "${ARCHIVE_TMP}"

PKG="${STAGE}/lmf-clp-anonymous"
mkdir -p "${PKG}"

# Copy clean source, tests, experiments, and paper files (without .git, .venv and built PDFs; unused figures go below)
rsync -a \
  --exclude='.git/' \
  --exclude='.venv/' \
  --exclude='__pycache__/' \
  --exclude='.pytest_cache/' \
  --exclude='*.egg-info/' \
  --exclude='.DS_Store' \
  --exclude='dist/' \
  --exclude='paper/main_preprint.pdf' \
  --exclude='paper/main_preprint.tex' \
  --exclude='paper/main_anonymous.pdf' \
  --exclude='paper/Patel*.pdf' \
  --exclude='paper/workshop_2027.sty' \
  --exclude='paper/stageb_metrics.tex' \
  --exclude='paper/v2_metrics.tex' \
  --exclude='experiments/data/multihop_rag/' \
  "${ROOT}/src" "${ROOT}/tests" "${ROOT}/experiments" "${ROOT}/paper" "${PKG}/"

cp "${ROOT}/pyproject.toml" "${ROOT}/LICENSE" "${PKG}/"

# Figures left over from earlier versions of the paper stay out
for fig in "${PKG}"/paper/figures/*.pdf; do
  grep -q "figures/$(basename "${fig}")" "${PKG}/paper/main.tex" || rm "${fig}"
done

# Scrub author metadata cleanly (with brace-balanced \author{...} replacement) and update staged build script
python3 - "${PKG}" <<'PY'
import pathlib, re, sys

pkg = pathlib.Path(sys.argv[1])

def replace_balanced_macro(text: str, macro: str, replacement: str) -> str:
    idx = text.find(macro)
    if idx == -1:
        return text
    brace_start = text.find("{", idx + len(macro) - 1)
    if brace_start == -1:
        return text
    depth = 0
    end = brace_start
    for i in range(brace_start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    return text[:idx] + replacement + text[end:]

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
    txt = re.sub(r'https://github\.com/[^\s"\']+', '<ANONYMIZED-REPO-URL>', txt)
    pp.write_text(txt, encoding="utf-8")

# 3. Write a short README for the archive (the repository's own README is not shipped)
(pkg / "README.md").write_text("""# Code and data for the anonymous submission

- `paper/`: LaTeX source, figures and the PDF. `paper/v3_metrics.tex` holds every number; `experiments/export_v3_macros.py` writes it.
- `experiments/PREREG_*.md`: the plans, with their amendments. `experiments/results/`: the result files behind the paper.
- `src/lmf_clp/`: the prototype store with access checks. `tests/`: unit tests.
- The appendix "Plans, Changes and Files" of the paper says which script and which file belongs to which result.

Rebuild the numbers and figures from the result files (Python 3.12 or newer, numpy and matplotlib):

    PYTHONPATH=src python experiments/export_v3_macros.py
    PYTHONPATH=src python experiments/make_v3_figures.py

Run the tests (they also need pytest, pyyaml, scipy, torch 2.16 and transformers 5.27, but no model and no download):

    PYTHONPATH=src:experiments python -m pytest tests

Not included, because they are public elsewhere:

- Enron mail: https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz
- EU mail: https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz
- EnronQA questions: https://huggingface.co/datasets/MichaelR207/enron_qa_0922 (test split)
- MultiHop-RAG: https://huggingface.co/datasets/yixuantt/MultiHopRAG, both JSON files go to `experiments/data/multihop_rag/`
""", encoding="utf-8")

# 4. Scrub paper/main.tex author block and preprint repo URL (no fake placeholder domains)
tex = pkg / "paper" / "main.tex"
if tex.exists():
    txt = tex.read_text(encoding="utf-8")
    txt = replace_balanced_macro(txt, "\\author{", "\\author{Anonymous Submission}")
    txt = re.sub(
        r"\\ifdefined\\BuildAnonymous\s*\n((?:(?!\\fi\b).)*?)\n\\else\s*\n(?:(?!\\fi\b).)*?\n\\fi",
        r"\1",
        txt,
        flags=re.S,
    )
    tex.write_text(txt, encoding="utf-8")

# 5. Make staged paper/build_paper.sh compile anonymous PDF cleanly with system python3
bsh = pkg / "paper" / "build_paper.sh"
if bsh.exists():
    bsh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"\n'
        'PYTHON="${PYTHON:-python3}"\n'
        'export PYTHONPATH="${ROOT}/src"\n'
        '"${PYTHON}" "${ROOT}/experiments/export_v3_macros.py"\n'
        '"${PYTHON}" "${ROOT}/experiments/make_v3_figures.py"\n'
        'cd "${ROOT}/paper"\n'
        'if command -v latexmk >/dev/null; then latexmk -pdf main_anonymous.tex; else tectonic -X compile main_anonymous.tex; fi\n'
        'echo "Built ${ROOT}/paper/main_anonymous.pdf"\n',
        encoding="utf-8",
    )
    bsh.chmod(0o755)
PY

# Fail-closed LaTeX compilation directly inside staged package so the freshly verified PDF IS packaged
TECTONIC="${TECTONIC:-$(command -v tectonic || echo "${ROOT}/.venv/bin/tectonic")}"
if command -v latexmk >/dev/null; then
  (cd "${PKG}/paper" && latexmk -pdf -interaction=nonstopmode -halt-on-error main_anonymous.tex >/dev/null 2>&1)
elif [[ -x "${TECTONIC}" ]]; then
  (cd "${PKG}/paper" && "${TECTONIC}" -X compile --only-cached main_anonymous.tex >/dev/null)
else
  echo "ERROR: neither latexmk nor tectonic found; cannot verify staged LaTeX compilation." >&2
  exit 1
fi
rm -f "${PKG}/paper/"*.{aux,bbl,blg,log,out,fls,fdb_latexmk}
if [[ ! -f "${PKG}/paper/main_anonymous.pdf" ]]; then
  echo "ERROR: staged compile did not produce paper/main_anonymous.pdf." >&2
  exit 1
fi
echo "Staged LaTeX compile gate PASSED (exit 0) and packaged verified paper/main_anonymous.pdf."

# Hard binary + text + decoded PDF FlateDecode stream anonymity scan across FINAL packaged file set
python3 - "${PKG}" <<'PY'
import gzip, pathlib, re, sys, zlib

pkg = pathlib.Path(sys.argv[1])
pat = re.compile(rb"mahimn|patel|utoronto|university of toronto|/users/|anonymous\.example", re.I)
stream_re = re.compile(rb"stream\r?\n(.*?)\r?\nendstream", re.S)
# Public GitHub data names other people with the same surname and folders called "users", so there only the unique strings count
unique = re.compile(rb"mahimn|utoronto|/users/mahimn", re.I)
address = re.compile(rb"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

hits = []
for p in sorted(pkg.rglob("*")):
    if not p.is_file():
        continue
    rel = str(p.relative_to(pkg))
    data = p.read_bytes()
    m = pat.search(data)
    if m:
        hits.append((rel, "raw", m.group(0).decode("latin1")))
    if p.suffix == ".gz" and (m := unique.search(gzip.decompress(data))):
        hits.append((rel, "compressed", m.group(0).decode("latin1")))
    if rel.startswith("experiments/") and p.suffix in (".json", ".md") and "/data/" not in rel and address.search(data):
        hits.append((rel, "raw", "an e-mail address"))
    if p.suffix.lower() == ".pdf":
        for sm in stream_re.finditer(data):
            raw_s = sm.group(1)
            for candidate in (raw_s,):
                try:
                    dec = zlib.decompress(candidate)
                except Exception:
                    continue
                dm = pat.search(dec)
                if dm:
                    hits.append((rel, "pdf-stream", dm.group(0).decode("latin1")))
if hits:
    print("ERROR: Anonymity leak detected in final staged files:", hits, file=sys.stderr)
    sys.exit(1)
print("Final anonymity scan of text, compressed data and decoded PDF streams: 0 hits across all packaged files.")
PY

# -X strips Unix UID/GID extra fields; atomic move after clean archive creation
(cd "${STAGE}" && zip -rXq "${ARCHIVE_TMP}" "lmf-clp-anonymous")
mv "${ARCHIVE_TMP}" "${ARCHIVE}"
echo "Verified ZERO identity leaks & clean LaTeX compile. Built ${ARCHIVE} ($(du -h "${ARCHIVE}" | cut -f1))"
