#!/usr/bin/env bash
# Build an identity-scrubbed anonymous supplementary archive for double-blind review.
# Fails hard if ANY identity string leaks (in text OR binary files) OR if staged LaTeX fails to compile.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIST_DIR="${ROOT}/dist"
STAGE="$(mktemp -d)"
ARCHIVE="${DIST_DIR}/lmf-clp-anonymous-supplement.zip"
trap 'rm -rf "${STAGE}"' EXIT

mkdir -p "${DIST_DIR}"
PKG="${STAGE}/lmf-clp-anonymous"
mkdir -p "${PKG}"

# Copy clean source, tests, experiments, and active paper files (excluding stale macros/figs, .git, .venv, preprint PDF)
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
  --exclude='paper/stageb_metrics.tex' \
  --exclude='paper/v2_metrics.tex' \
  --exclude='paper/figures/fig1_acl_sharing.pdf' \
  --exclude='paper/figures/fig1_acl_sharing_v2.pdf' \
  --exclude='paper/figures/fig2_stageb_pareto.pdf' \
  --exclude='paper/figures/fig2_v2_pareto.pdf' \
  --exclude='experiments/data/multihop_rag/' \
  "${ROOT}/src" "${ROOT}/tests" "${ROOT}/experiments" "${ROOT}/paper" "${PKG}/"

cp "${ROOT}/pyproject.toml" "${ROOT}/LICENSE" "${ROOT}/README.md" "${PKG}/"

# Scrub author metadata cleanly (with brace-balanced \author{...} replacement!) and update staged build script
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
    txt = re.sub(r'https://github\.com/[^\s"\']+', 'https://anonymous.4open.science/r/lmf-clp', txt)
    pp.write_text(txt, encoding="utf-8")

# 3. Scrub README.md (and remove references to non-shipped build_anonymous_supplement.sh / main_preprint.pdf)
rd = pkg / "README.md"
if rd.exists():
    txt = rd.read_text(encoding="utf-8")
    txt = re.sub(r'https://github\.com/mahimn[^\s\)\]]+', '<ANONYMIZED-REPO-URL>', txt, flags=re.I)
    txt = re.sub(r'mahimn[^\s\)\],]*', 'anonymous', txt, flags=re.I)
    txt = txt.replace("paper/main_preprint.pdf", "paper/main_anonymous.pdf")
    txt = txt.replace("./scripts/build_anonymous_supplement.sh", "# (anonymous supplement already packaged)")
    rd.write_text(txt, encoding="utf-8")

# 4. Scrub paper/main.tex author block and preprint repo URL (no fake placeholder domains)
tex = pkg / "paper" / "main.tex"
if tex.exists():
    txt = tex.read_text(encoding="utf-8")
    txt = replace_balanced_macro(txt, "\\author{", "\\author{Anonymous Submission}")
    txt = re.sub(
        r"\\ifdefined\\BuildAnonymous\s*\\paragraph\{Reproducibility\.\}.*?\\fi",
        r"\\paragraph{Reproducibility.} Anonymized code, tests, ownership snapshots, analysis plan, and primary JSON logs are included in the supplementary archive.",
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
        'TECTONIC="${TECTONIC:-$(command -v tectonic)}"\n'
        '"${PYTHON}" "${ROOT}/experiments/export_v3_macros.py"\n'
        '"${PYTHON}" "${ROOT}/experiments/make_v3_figures.py"\n'
        'cd "${ROOT}/paper"\n'
        '"${TECTONIC}" -X compile --only-cached main_anonymous.tex\n'
        'echo "Built ${ROOT}/paper/main_anonymous.pdf"\n',
        encoding="utf-8",
    )
    bsh.chmod(0o755)
PY

# Hard binary + text anonymity verification gate across EVERY file in staged archive
python3 - "${PKG}" <<'PY'
import pathlib, re, sys

pkg = pathlib.Path(sys.argv[1])
pat = re.compile(rb"mahimn|patel|utoronto|university of toronto|/users/", re.I)
hits = []
for p in sorted(pkg.rglob("*")):
    if p.is_file():
        data = p.read_bytes()
        m = pat.search(data)
        if m:
            hits.append((str(p.relative_to(pkg)), m.group(0).decode("latin1")))
if hits:
    print("ERROR: Anonymity leak detected in staged supplementary archive:", hits, file=sys.stderr)
    sys.exit(1)
print("Binary + text anonymity scan: 0 hits across all staged files.")
PY

# Hard LaTeX compilation gate: fail closed if tectonic is unavailable or if staged compilation fails!
TECTONIC="${TECTONIC:-$(command -v tectonic || echo "${ROOT}/.venv/bin/tectonic")}"
if [[ ! -x "${TECTONIC}" ]]; then
  echo "ERROR: tectonic binary not found; cannot verify staged LaTeX compilation." >&2
  exit 1
fi
TEST_BUILD="${STAGE}/tex_compile_check"
cp -R "${PKG}/paper" "${TEST_BUILD}"
(cd "${TEST_BUILD}" && "${TECTONIC}" -X compile --only-cached main_anonymous.tex >/dev/null)
echo "Staged LaTeX compile gate PASSED (exit 0)."

rm -f "${ARCHIVE}"
(cd "${STAGE}" && zip -rq "${ARCHIVE}" "lmf-clp-anonymous")
echo "Verified ZERO identity leaks & clean LaTeX compile. Built ${ARCHIVE} ($(du -h "${ARCHIVE}" | cut -f1))"
