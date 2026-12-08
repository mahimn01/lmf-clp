# LMF-CLP: Permission-Factored Context Ledgers

Avoiding multi-source audience collapse in governed multi-user agent memory, and comparing per-document representations (`LMF-Summary`, `LMF-BM25`, and `LMF-CLP` with/without deterministic quote-and-expression auditing) across structured engineering files and open-domain multi-hop prose.

Working paper: **[`paper/main_preprint.pdf`](paper/main_preprint.pdf)** (*Permission-Factored Context Ledgers: Avoiding Audience Collapse in Multi-Document Agent Memory*).

## What this repository studies

Recent shared-memory frameworks for enterprise agents (`MAP-Graph`, `AkasicMEM`, `Collaborative Memory`) synthesize derived memories across multiple source files and restrict each derived entry to the **intersection** of its sources' access lists. We measure how much cross-user sharing survives under multi-source intersections on real multi-team repository graphs, and evaluate which per-document representations work best once cached artifacts are factored strictly per `(document, version)` (**Lazy-Meet Factoring**, LMF):

1. **Audience collapse on 480 real merged PRs + committed `CODEOWNERS` / `OWNERS` (`experiments/exp1_codeowners_trace.py`):** Replaying 120 merged multi-file pull requests per repository across `envoyproxy/envoy` (`CODEOWNERS`), `kubernetes/kubernetes` (`OWNERS` + `OWNERS_ALIASES`), `kubernetes-sigs/cluster-api` (`OWNERS` + `OWNERS_ALIASES`), and `knative/serving` (`OWNERS` + `OWNERS_ALIASES` single-team boundary control), multi-file intersections collapse median authorized audiences from `6–10` engineers per file down to `0–3` engineers in all three multi-team repositories (`64.9%`–`83.5%` arity-weighted narrow work $\le 3$ engineers, including `23.3%`–`34.2%` empty cross-file intersections in Kubernetes and Envoy), versus `0.0%` in single-team `knative/serving`. Factoring cached state per document behind Zanzibar-style scoped `(p, d)` consistency leases lowers narrow work in the multi-team repositories to `23.5%`–`36.4%` (`16.6%`–`29.4%` when read-time joins use zero LLM tokens).
2. **Domain split across structured code/postmortems vs. external open-domain journalism (`experiments/exp2_full_overhaul_mlx.py`):** Under identical sub-tokenized Okapi BM25 ranking across 7 arms on `Qwen3.5-4B-4bit` and `Qwen3.5-9B-4bit`:
   - **3-seed template-free code, YAML, and untagged superseding postmortems (75 queries across seeds `101, 102, 103`, zero backticks, zero `[seq=n]` tags, 3-step arithmetic):** Structured span ledgers (`LMF-CLP-NoGate`) lead at **`96.7%` [`91.7, 100.0`]** on 4B and **`91.7%` [`85.0, 98.3`]** on 9B (vs. `90.0%` and `70.0%` for `LMF-BM25`, which retains superseded postmortem paragraphs).
   - **External `MultiHop-RAG` news benchmark (Tang & Yang, COLM 2024; 32 multi-article queries across 20 shared articles):** Overlapping permission-filtered BM25 chunks (`LMF-BM25`) lead compressed representations at **`62.5%` [`41.7, 79.2`]** on 4B and **`54.2%` [`33.3, 75.0`]** on 9B at `0.46x` tokens and `0` ingestion cost, outperforming abstractive summaries and non-overlapping paragraph ledgers.
   - **Isolating the deterministic quote-and-expression audit gate (`Isolated-Full+Gate` and `LMF-CLP`):** Enabling `+Gate` eliminates forced-answer unmarked errors on structured engineering specs (`24 -> 0` and `25 -> 0` on 4B; `24 -> 1` and `24 -> 0` on 9B) at `~1.8x–2.1x` latency and lower recall, while over-abstaining on open-domain journalism where quantities are phrased verbally (e.g., `"$92.8 million"`).

## Quick start

The core library (`lmf_clp`) uses only the Python standard library (Python 3.12+) and makes no network calls.

```bash
git clone https://github.com/mahimn01/lmf-clp.git
cd lmf-clp
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

## Results summary

### 1. Real `CODEOWNERS` & Kubernetes `OWNERS` trace (480 merged multi-file PRs)

All narrow-work columns ($\le 3$ engineers) use identical arity weighting so $M_2(\rho) = (M_1 + \rho M_{\mathrm{mono}})/(1+\rho)$ holds identically:

| Repository (Committed Ownership Roster) | Files ($k \le 15$ / Raw) | Mean $k$ | Median Aud. (Doc $\to$ Meet) | Empty Meet | Mono. $M_{\mathrm{mono}}$ | Named-Team Cover | Doc Floor $M_1$ | LMF $M_2$ ($\rho=0.15$ / $0$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `envoyproxy/envoy` (`CODEOWNERS`) | 661 / 835 | 8.66 | 6 $\to$ 2 | 34.2% | 83.5% | 94.9% | 29.4% | **36.4%** (29.4%) |
| `kubernetes/kubernetes` (leaf `OWNERS`) | 393 / 556 | 5.88 | 10 $\to$ 0 | 23.3% | 69.4% | 76.5% | 16.6% | **23.5%** (16.6%) |
| `kubernetes-sigs/cluster-api` (leaf `OWNERS`) | 352 / 457 | 6.70 | 10 $\to$ 3 | 5.8% | 64.9% | 64.9% | 18.3% | **24.4%** (18.3%) |
| `knative/serving` (1-team boundary control) | 302 / 580 | 4.68 | 8 $\to$ 8 | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** (0.0%) |
| `kubernetes/kubernetes` (inherited root admins) | 393 / 556 | 5.88 | 23 $\to$ 9 | 0.8% | 3.5% | 45.9% | 0.1% | **0.6%** (0.1%) |

### 2. Seven-arm QA ablation (Suite A: 3 seeds `101, 102, 103`; Suite B: External `MultiHop-RAG`)

| Model | Arm | Suite A Acc. (95% CI) | Suite A Unmarked Err. (A/F) | Suite A Tok. / Time | `MultiHop-RAG` Acc. (95% CI) | `MultiHop-RAG` Tok. / Time |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | `Isolated-Full` | 85.0% [75.0, 93.3] | 9 / 24 | 1.00x / 1.00x | 70.8% [50.0, 87.5] | 1.00x / 1.00x |
| `Qwen3.5-4B` | `Isolated-Full+Gate` | 78.3% [66.7, 88.3] | 4 / 0 | 1.71x / 1.84x | 12.5% [0.0, 25.0] | 1.70x / 2.85x |
| `Qwen3.5-4B` | `Mono-Lattice` | 85.0% [75.0, 93.3] | 15 / 33 | 1.41x / 2.32x | 20.8% [4.2, 37.5] | 0.28x / 0.93x |
| `Qwen3.5-4B` | `LMF-Summary` | 70.0% [58.3, 81.7] | 20 / 36 | 1.11x / 1.45x | 29.2% [12.5, 50.0] | 0.21x / 0.50x |
| `Qwen3.5-4B` | `LMF-BM25` | 90.0% [81.7, 96.7] | 8 / 38 | 1.26x / 1.25x | **62.5% [41.7, 79.2]** | **0.46x / 0.48x** |
| `Qwen3.5-4B` | **`LMF-CLP-NoGate`** | **96.7% [91.7, 100.0]** | 2 / 25 | **1.34x / 1.17x** | 29.2% [12.5, 50.0] | 0.24x / 0.31x |
| `Qwen3.5-4B` | **`LMF-CLP`** | 86.7% [78.3, 95.0] | **4 / 0** | 2.05x / 2.00x | 0.0% [0.0, 0.0] | 0.38x / 0.92x |
| `Qwen3.5-9B` | `Isolated-Full` | 83.3% [73.3, 91.7] | 11 / 24 | 1.00x / 1.00x | 58.3% [37.5, 79.2] | 1.00x / 1.00x |
| `Qwen3.5-9B` | `Isolated-Full+Gate` | 83.3% [73.3, 91.7] | 2 / 1 | 1.69x / 2.00x | 16.7% [4.2, 33.3] | 1.73x / 3.18x |
| `Qwen3.5-9B` | `Mono-Lattice` | 80.0% [70.0, 90.0] | 19 / 22 | 1.50x / 2.66x | 8.3% [0.0, 20.8] | 0.28x / 0.94x |
| `Qwen3.5-9B` | `LMF-Summary` | 76.7% [65.0, 86.7] | 19 / 32 | 1.26x / 1.74x | 0.0% [0.0, 0.0] | 0.22x / 0.52x |
| `Qwen3.5-9B` | `LMF-BM25` | 70.0% [58.3, 81.7] | 18 / 25 | 1.23x / 1.06x | **54.2% [33.3, 75.0]** | **0.46x / 0.46x** |
| `Qwen3.5-9B` | **`LMF-CLP-NoGate`** | **91.7% [85.0, 98.3]** | 5 / 24 | **1.32x / 0.98x** | 4.2% [0.0, 12.5] | 0.24x / 0.31x |
| `Qwen3.5-9B` | **`LMF-CLP`** | 85.0% [75.0, 93.3] | **0 / 0** | 2.02x / 2.08x | 0.0% [0.0, 0.0] | 0.40x / 1.23x |

## Reproducing everything

```bash
pip install -e ".[dev,mlx]"

# 1. Evaluate 480 merged PRs + committed CODEOWNERS/OWNERS + lease churn & 3,000 refusal-timing probes
python experiments/exp1_codeowners_trace.py

# 2. Download MultiHop-RAG (ODC-BY) and run 3-seed Suite A + MultiHop-RAG across Qwen3.5-4B & 9B
python experiments/exp2_full_overhaul_mlx.py --seeds 101 102 103 --out experiments/results/exp2_overhaul_results.json

# 3. Export verified LaTeX macros, generate vector figures, and compile PDFs
./paper/build_paper.sh
```

## License

MIT. See [LICENSE](LICENSE).
