# LMF-CLP: Ownership Inheritance, Per-Document Factoring, and Verification Limits in Multi-Source Agent Memory

Studying when multi-source derived agent memory suffers audience collapse across real repository governance rules, and running an 11-arm unquantized `bfloat16` H100 ablation comparing per-document representations (`LMF-Summary`, `LMF-BM25`, `LMF-BM25-NoOverlap`, `LMF-CLP-NoSup`, `LMF-CLP-NoGate`, `LMF-CLP`) against strictly size-matched tuple dossiers (`Mono-Lattice`), raw full text (`Isolated-Full`), and parametric memorization controls (`No-Context`, `No-Context-AllowAbstain`).

Working paper (8-page ACL/COLING main body + Limitations, References, and Appendices): **[`paper/main_preprint.pdf`](paper/main_preprint.pdf)** (*When Does Multi-Source Agent Memory Collapse? Ownership Inheritance, Per-Document Factoring, and Verification Limits*).

## Key findings

1. **Ownership collapse across 720 merged multi-file PRs (`experiments/exp1_codeowners_trace.py`):** Using committed review rosters as observable proxies for subsystem boundaries (not read ACLs), disjoint leaf `CODEOWNERS` collapses tuple intersections on `vllm` and `envoy` (`34.2%–45.8%` empty-meet PRs, relative retention $R_{\mathrm{min}} = 38.7\%\text{--}46.0\%$; `airflow` retains `81.8%`), whereas ancestor-inheriting Prow `OWNERS` holds empty meets to `0.0%–0.8%` ($R_{\mathrm{min}} = 71.5\%\text{--}100.0\%$). Auditing `kubernetes/kubernetes` shows only `16/706` (`2.3%`) of file slots reach root `/OWNERS` (`114/120` PRs unchanged if root is emptied); sharing instead stems from subtree-root inheritance plus a 5-person cross-subtree roster.
2. **Per-document factoring vs. strictly larger tuple dossiers (`experiments/modal_lmf_clp_v3.py`):** Across `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B` (unquantized `bfloat16` H100 vLLM) on Suite A v3 (150 technical spec queries at uniform `max_tokens=512`) and Suite B v3 (160 external `MultiHop-RAG` queries), zero-ingestion per-document retrieval (`LMF-BM25-NoOverlap`, `LMF-CLP-NoSup`) matches or exceeds strictly larger `Mono-Lattice` tuple dossiers in all four cells at `2.4x–4.2x` fewer total tokens—leading by `+31.7` to `+33.3` pts on 9B `MultiHop-RAG` (`64.2%–65.8%` vs. `32.5%`, Holm $p < 10^{-6}$). Holding abstractive form fixed, per-document `LMF-Summary` also outperforms `Mono-Lattice` on 9B `MultiHop-RAG` (`51.7%` vs. `32.5%`, Holm $p = 0.004$) at `2.5x` fewer tokens.
3. **Three instructive negative and diagnostic findings:**
   - **LLM supersession prompt fragility:** `LMF-CLP-NoGate` vs. zero-ingestion `LMF-CLP-NoSup` yields zero detectable accuracy difference in any cell (all Holm $p = 1.000$; `0–0–24` template ties), because `MD_SUPERSESSION_SYS` emitted empty active-lists on `30/30` postmortems on 4B and `19/30` on 9B.
   - **Parametric memorization vs. null abstention:** Must-answer `No-Context` scores `70.8%` on 9B `MultiHop-RAG` (exceeding every retrieval arm's `59.2%–65.8%`), yet fails every null query (`0.0%` null abstention). Even `No-Context-AllowAbstain` still fabricates answers on `40.0%–57.5%` of null queries (`60.0%` / `42.5%` abstention) vs. `100.0%` null abstention for every context-bearing arm.
   - **Deterministic `+Gate` verification limits:** Removing decode-cap truncation (`max_tokens=512`, `0–1` allowed cap hits) leaves answerable forced-error drops non-significant (Holm $p = 0.344\text{--}1.000$). Moreover, `+Gate` falsely certifies `10/30` (`Isolated-Full+Gate`) and `16/30` (`LMF-CLP`) unanswerable forced guesses on 9B, and collapses to `12.5%–35.8%` on free-form `MultiHop-RAG` journalism.

## Results summary (`bfloat16` H100 v3)

| Model | Arm | Suite A Acc. (95% CI) | Suite A Unmk. (F/FA) | Suite A Unans. Cert. (F) | Suite A Rel. Tok. | `MultiHop-RAG` Acc. (95% CI) | `MultiHop-RAG` Null Abst. | `MultiHop-RAG` Rel. Tok. |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | `No-Context` | 17.5% [10.8, 24.2] | 119 / 89 | 30 | 0.14x | 63.3% [55.0, 71.7] | 0.0% | 0.03x |
| `Qwen3.5-4B` | `No-Context-AllowAbstain` | 13.3% [7.5, 19.2] | 14 / 14 | 30 | 0.18x | 46.7% [37.5, 55.8] | 42.5% | 0.03x |
| `Qwen3.5-4B` | `Isolated-Full` | 93.3% [88.3, 97.5] | 28 / 3 | 30 | 1.00x | 78.3% [70.8, 85.8] | 100.0% | 1.00x |
| `Qwen3.5-4B` | `Isolated-Full+Gate` | 93.3% [88.3, 97.5] | 0 / 0 | 0 | 1.34x | 12.5% [7.5, 18.3] | 100.0% | 1.66x |
| `Qwen3.5-4B` | `Mono-Lattice` | 92.5% [87.5, 96.7] | 41 / 12 | 30 | 2.40x | 58.3% [50.0, 67.5] | 100.0% | 1.33x |
| `Qwen3.5-4B` | `LMF-Summary` | 94.2% [89.2, 97.5] | 37 / 8 | 30 | 1.71x | 55.8% [46.7, 65.0] | 100.0% | 0.51x |
| `Qwen3.5-4B` | `LMF-BM25` | 99.2% [97.5, 100.0] | 27 / 4 | 30 | 1.01x | 63.3% [55.0, 71.7] | 100.0% | 0.32x |
| `Qwen3.5-4B` | `LMF-BM25-NoOverlap` | 95.0% [90.8, 98.3] | 27 / 3 | 30 | 0.91x | 65.8% [57.5, 74.2] | 100.0% | 0.32x |
| `Qwen3.5-4B` | `LMF-CLP-NoSup` | 99.2% [97.5, 100.0] | 28 / 3 | 30 | 0.97x | 65.8% [57.5, 74.2] | 100.0% | 0.34x |
| `Qwen3.5-4B` | `LMF-CLP-NoGate` | 99.2% [97.5, 100.0] | 29 / 3 | 30 | 1.13x | 65.8% [57.5, 74.2] | 100.0% | 0.43x |
| `Qwen3.5-4B` | `LMF-CLP` | 92.5% [87.5, 96.7] | 2 / 2 | 0 | 1.49x | 15.0% [9.2, 21.7] | 100.0% | 0.69x |
| `Qwen3.5-9B` | `No-Context` | 17.5% [10.8, 24.2] | 129 / 99 | 30 | 0.14x | 70.8% [62.5, 79.2] | 0.0% | 0.03x |
| `Qwen3.5-9B` | `No-Context-AllowAbstain` | 6.7% [2.5, 11.7] | 7 / 7 | 30 | 0.18x | 44.2% [35.0, 52.5] | 60.0% | 0.03x |
| `Qwen3.5-9B` | `Isolated-Full` | 99.2% [97.5, 100.0] | 34 / 6 | 30 | 1.00x | 76.7% [69.2, 84.2] | 100.0% | 1.00x |
| `Qwen3.5-9B` | `Isolated-Full+Gate` | 85.8% [79.2, 91.7] | 10 / 0 | 10 | 1.34x | 26.7% [19.2, 35.0] | 100.0% | 1.37x |
| `Qwen3.5-9B` | `Mono-Lattice` | 90.8% [85.0, 95.8] | 38 / 8 | 30 | 2.43x | 32.5% [24.2, 41.7] | 100.0% | 1.33x |
| `Qwen3.5-9B` | `LMF-Summary` | 94.2% [90.0, 97.5] | 38 / 8 | 30 | 1.79x | 51.7% [42.5, 60.0] | 100.0% | 0.52x |
| `Qwen3.5-9B` | `LMF-BM25` | 98.3% [95.8, 100.0] | 30 / 3 | 30 | 1.02x | 59.2% [50.0, 68.3] | 100.0% | 0.32x |
| `Qwen3.5-9B` | `LMF-BM25-NoOverlap` | 93.3% [88.3, 97.5] | 32 / 4 | 30 | 0.92x | 64.2% [55.8, 72.5] | 100.0% | 0.32x |
| `Qwen3.5-9B` | `LMF-CLP-NoSup` | 93.3% [89.2, 97.5] | 27 / 2 | 30 | 0.97x | 65.8% [57.5, 74.2] | 100.0% | 0.34x |
| `Qwen3.5-9B` | `LMF-CLP-NoGate` | 93.3% [89.2, 97.5] | 27 / 2 | 30 | 1.14x | 65.8% [57.5, 74.2] | 100.0% | 0.43x |
| `Qwen3.5-9B` | `LMF-CLP` | 94.2% [90.0, 97.5] | 17 / 1 | 16 | 1.45x | 35.8% [27.5, 44.2] | 100.0% | 0.55x |

## Quick start and reproduction

The core library (`lmf_clp`) uses only the Python standard library (Python 3.12+) and makes no network calls.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest

# 1. Replay 720 merged PRs across 6 repos (CODEOWNERS vs Prow OWNERS) + lease churn & 3,000 timing probes
python experiments/exp1_codeowners_trace.py

# 2. Run the 11-arm unquantized bfloat16 vLLM evaluation on Modal H100
modal run experiments/modal_lmf_clp_v3.py

# 3. Export 2,035 verified LaTeX macros, generate TrueType-only figures, and compile PDFs
./paper/build_paper.sh

# 4. Build leak-checked double-blind supplementary archive
./scripts/build_anonymous_supplement.sh
```

## License

MIT. See [LICENSE](LICENSE).
