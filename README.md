# LMF-CLP: Ownership Inheritance, Per-Document Factoring, and Verification Limits in Multi-Source Agent Memory

Studying when multi-source derived agent memory suffers audience collapse across real repository governance rules, and running an exploratory 11-arm unquantized `bfloat16` H100 ablation + v4 untruncated/cross-swap/compact controls comparing per-document representations (`LMF-Summary`, `LMF-BM25`, `LMF-BM25-NoOverlap`, `LMF-CLP-NoSup`, `LMF-CLP-NoGate`, `LMF-CLP`) against larger-budget, untruncated, and compact tuple dossiers (`Mono-Lattice`), raw full text (`Isolated-Full`), and closed-book controls (`No-Context`, `No-Context-AllowAbstain`).

Working paper (8-page ACL/COLING main body + Limitations, References, and Appendices): **[`paper/main_preprint.pdf`](paper/main_preprint.pdf)** (*When Does Multi-Source Agent Memory Collapse? Ownership Inheritance, Per-Document Factoring, and Verification Limits*).

## Key findings

1. **Ownership collapse across 720 merged multi-file PRs (`experiments/exp1_codeowners_trace.py`):** Using committed review rosters as observable proxies for subsystem boundaries (not read ACLs), disjoint leaf `CODEOWNERS` collapses tuple intersections on `vllm` and `envoy` (`34.2%–45.8%` empty-meet PRs, relative retention $R_{\mathrm{min}} = 38.7\%\text{--}46.0\%$; `airflow` retains `81.8%`), whereas ancestor-inheriting Prow `OWNERS` holds empty meets to `0.0%–0.8%` ($R_{\mathrm{min}} = 71.5\%\text{--}100.0\%$). Auditing `kubernetes/kubernetes` shows only `16/706` (`2.3%`) of file slots reach root `/OWNERS` (`114/120` PRs unchanged if root is emptied); sharing instead stems from subtree-root inheritance plus a 5-person cross-subtree roster.
2. **Per-document factoring vs. larger-budget, untruncated, and compact tuple dossiers (`experiments/modal_lmf_clp_v3.py`, `experiments/modal_lmf_clp_v4_controls.py`):** Across `Qwen/Qwen3.5-4B` and `Qwen/Qwen3.5-9B` (unquantized `bfloat16` H100 vLLM `0.35.0`) on Suite A v3 (150 technical spec queries at `max_tokens=512`) and Suite B v3 (160 oracle-document `MultiHop-RAG` queries), zero-ingestion per-document retrieval (`LMF-BM25-NoOverlap`, `LMF-CLP-NoSup`) is statistically indistinguishable from larger-budget `Mono-Lattice` on specs and 4B news, and outperforms it by `+31.7` to `+33.3` pts on 9B `MultiHop-RAG` (`64.2%–65.8%` vs. `32.5%`, Holm $p = 1.5\times 10^{-6}$ and $p < 10^{-6}$). Because v3 news dossiers hit their 1,400-token ingestion cap (`99.0%–99.6%` of cap), our v4 prompt-matched follow-up (`0/116` and `0/79` cap hits, zero input clipping, all generated texts saved) confirms retrieval still beats untruncated 9B dossiers by `+15.8` to `+17.5` pts (`64.2%–65.8%` vs. `48.3%`, $p = 0.008$ and $p = 0.003$) and beats genuinely compact dossiers (`Mono-Lattice-Short`, `40.8%` on both models) by `+23.3` to `+25.0` pts ($p \le 4.1\times 10^{-5}$), while a 2×2 cross-model swap isolates 9B's deficit to multi-article writer brevity collapse (`3,433` vs. `5,078` chars). Raw `Isolated-Full` remains the strongest accuracy baseline (`78.3%` / `76.7%` on news; `99.2%` on 9B specs).
3. **Three instructive negative and diagnostic findings:**
   - **LLM supersession could not be evaluated:** `LMF-CLP-NoGate` vs. `LMF-CLP-NoSup` yields `0–0–24` template ties (Holm $p = 1.000$) because `MD_SUPERSESSION_SYS` emitted empty active-lists on `30/30` postmortems on 4B and `19/30` on 9B while the baseline already scored `30/30` on supersession queries.
   - **Closed-book behavior depends on abstention permission and category:** Must-answer `No-Context` scores `70.8%` on 9B `MultiHop-RAG` (`0.0%` null abstention), whereas like-for-like `No-Context-AllowAbstain` scores `46.7%` / `44.2%` overall (`42.5%` / `60.0%` null abstention vs. `100.0%` for all context arms) yet still matches retrieval on temporal questions and comes within `0–5` pts on 9B inference. Under a joint 160-question score (correct answerable + abstained null), context arms clearly beat closed-book (`83.8%` / `82.5%` Full, `69.4%–74.4%` retrieval vs. `45.6%–53.1%` closed-book).
   - **Deterministic `+Gate` verification limits:** Relaxing Suite A's cap to `512` leaves answerable forced-error drops non-significant (Holm $p = 0.344\text{--}1.000$; 8 forced cap hits remain on 9B `Isolated-Full`). `+Gate` catches all 30 forced unanswerable guesses on 4B (`0/30` certified) and cuts total forced errors in 3/4 gated pairs, yet still falsely certifies `10/30` (`Isolated-Full+Gate`) and `16/30` (`LMF-CLP`) unanswerable guesses on 9B and collapses to `12.5%–35.8%` on free-form news.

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

# 2. Download public MultiHop-RAG dataset (`yixuantt/MultiHop-RAG` on HuggingFace) into experiments/data/multihop_rag/
#    containing `corpus.json` and `MultiHopRAG.json`, then run the 11-arm v3 + v4 control evaluations on Modal H100:
modal run experiments/modal_lmf_clp_v3.py
modal run experiments/modal_lmf_clp_v4_controls.py

# 3. Export 2,275 verified LaTeX macros, generate TrueType-only figures, and compile PDFs
./paper/build_paper.sh

# 4. Build leak-checked double-blind supplementary archive
./scripts/build_anonymous_supplement.sh
```

## License

MIT. See [LICENSE](LICENSE).
