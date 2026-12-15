# LMF-CLP: Ownership Inheritance vs. Per-Document Factoring in Multi-Source Agent Memory

Studying when multi-source derived agent memory suffers audience collapse across real repository governance rules, and comparing per-document representations (`LMF-Summary`, `LMF-BM25`, and `LMF-CLP` with/without deterministic quote-and-expression auditing) against budget-matched tuple-intersection memory (`Mono-Lattice`).

Working paper (6-page main body + references & appendix): **[`paper/main_preprint.pdf`](paper/main_preprint.pdf)** (*When Does Multi-Source Agent Memory Collapse? Ownership Inheritance vs. Per-Document Factoring*).

## What this repository studies

Recent shared-memory frameworks for enterprise agents (`MAP-Graph`, `AkasicMEM`, `Collaborative Memory`) synthesize derived memories across multiple source files and restrict each derived entry to the **intersection** of its sources' access lists. Using committed review-ownership rosters (not read ACLs) as observable proxies for subsystem boundaries, we measure how much cross-user sharing survives under multi-source intersections across different repository governance models, and test whether caching strictly one artifact per `(document, version)` (**Lazy-Meet Factoring**, LMF) sacrifices multi-document QA accuracy:

1. **Symmetric ownership regimes, relative audience retention $R_{\mathrm{min}}$, and audience collapse across 720 merged PRs (`experiments/exp1_codeowners_trace.py`):** Replaying 120 merged multi-file pull requests per repository across six public codebases under both their native ownership rules and bidirectional counterfactual flips shows that collapse is governed by whether subdirectories inherit a shared root group:
   - **Non-inheriting GitHub `CODEOWNERS`** (`vllm-project/vllm`, `envoyproxy/envoy`, `apache/airflow`, where the last matching rule wins): multi-file intersections restrict `44.9%–91.6%` of arity-weighted work to $\le 3$ engineers (`5.0%–45.8%` of PRs have zero shared owners) and retain only $R_{\mathrm{min}} = 38.7\%\text{--}81.8\%$ of the narrowest touched file's audience. Merely unioning matching path patterns *without* a root super-group (`pattern-union`) leaves narrow work at `40.0%–88.4%` because cross-directory PRs touch non-nested sibling subtrees, whereas adding Prow-style root-plus-pattern inheritance drops narrow work to `0.0%` across all three (`99.7%–100%` retention). Factoring cached state per document behind Zanzibar-style scoped `(p, d)` consistency leases retains `100%` of single-file audiences at zero join cost (`20.9%–53.6%` narrow work at $\rho = 0$; `24.1%–58.5%` at $\rho = 0.15$).
   - **Ancestor-inheriting Kubernetes Prow `OWNERS`** (`kubernetes/kubernetes`, `kubernetes-sigs/cluster-api`, and single-team `knative/serving`, where ancestor `OWNERS` cascade downward unless `no_parent_owners: true` opts out): cascading root approvers keep narrow work at `0.0%–3.5%` ($R_{\mathrm{min}} = 71.5\%\text{--}100\%$), jumping to `64.9%–69.4%` narrow ($R_{\mathrm{min}} = 42.0\%\text{--}86.6\%$) in multi-SIG repos when ancestor inheritance is disabled (`leaf-only`).
2. **Budget-matched multi-document QA across 5-seed code/postmortems and external `MultiHop-RAG` (`experiments/exp2_full_overhaul_mlx.py`):** Sharing the same sub-tokenized Okapi BM25 ranker and matched query-context budgets across 7 arms on `Qwen3.5-4B-4bit` and `Qwen3.5-9B-4bit`:
   - **Per-document artifacts vs. budget-matched tuple memory:** Once `Mono-Lattice` is given a $k$-balanced ~5,000-character dossier covering all $k$ `MultiHop-RAG` articles evenly (`0.34x` query tokens vs. `0.36x–0.38x` for `LMF-BM25` and `LMF-CLP-NoGate`), its accuracy rises to `55.0%` on 4B and `68.3%` on 9B—statistically tying `LMF-CLP-NoGate` on 9B (`66.7%`, Holm $p = 1.000$; `LMF-BM25` `58.3%`, Holm $p = 0.952$) while `LMF-CLP-NoGate` leads by `+15.0` points on 4B (`70.0%` vs. `55.0%`, raw $p = 0.035$, Holm $p = 0.105$; `LMF-BM25` `56.7%`). However, synthesizing 55 tuple dossiers forces `Mono-Lattice` to spend `272.3k–273.5k` ingestion tokens (`1.25x–1.26x` total tokens)—more total tokens than reading raw full text on every query—whereas per-document `LMF-CLP-NoGate` builds 27 reusable article ledgers once (`23.5k` ingestion tokens, `0.46x` total tokens, `7.9x–15.1x` lower latency) and `LMF-BM25` pays `0` ingestion tokens (`0.36x` total tokens, `10.9x–19.9x` lower latency).
   - **5-seed template-free code, YAML, and untagged superseding postmortems (150 queries across seeds `101..105`, 30/category, zero backticks, zero `[seq=n]` tags):** `LMF-CLP-NoGate` (`91.7%` on both 4B and 9B) matches `Mono-Lattice` on 4B (`89.2%`) and leads it on 9B (`82.5%`, Holm $p = 0.004$) at `3.2x–4.8x` lower latency, and leads `LMF-BM25` significantly on 9B (`91.7%` `[85.8, 95.8]` vs. `71.7%` `[63.3, 80.0]`, Holm $p = 5.8 \times 10^{-4}$; overlapping on 4B, `91.7%` vs. `83.3%`, Holm $p = 0.166$), driven by self-overwriting postmortems (`100.0%` vs. `33.3%` on 9B).
   - **Optional deterministic quote-and-expression gate (`+Gate`):** Reaches the highest 9B Suite A accuracy (`94.2%` `[90.0, 98.3]`, `0/0` unmarked errors at `2.00x` tokens and `2.22x` time) and eliminates forced-answer unmarked errors (`48–51 -> 0` on 4B; `46–56 -> 0–1` on 9B), but lowers 4B Suite A accuracy (`91.7% -> 82.5%`) and fails on free-form journalism (`6.7%–18.3%` on `MultiHop-RAG`).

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

### 1. Native and counterfactual `CODEOWNERS` vs. Prow `OWNERS` trace (720 merged multi-file PRs)

All narrow-work columns ($\le 3$ engineers) use identical arity weighting so $M_2(\rho) = (M_1 + \rho M_{\mathrm{mono}})/(1+\rho)$ holds identically:

| Repository (Ownership Semantics) | Files ($k \le 15$ / Raw) | Mean $k$ | Median Aud. (Doc $\to$ Meet) | Ret. $R_{\mathrm{min}}$ | Empty Meet | Mono. $M_{\mathrm{mono}}$ | Named-Team Cover | LMF $M_1$ ($\rho=0$) | LMF $M_2$ ($\rho=0.15$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vllm-project/vllm` (native `CODEOWNERS`) | 534 / 638 | 5.47 | 3 $\to$ 0 | 38.7% | 45.8% | 91.6% | 97.9% | 53.6% | 58.5% |
| `envoyproxy/envoy` (native `CODEOWNERS`) | 661 / 835 | 8.66 | 6 $\to$ 2 | 46.0% | 34.2% | 83.5% | 94.9% | 29.4% | 36.4% |
| `apache/airflow` (native `CODEOWNERS`) | 435 / 493 | 5.29 | 7 $\to$ 5 | 81.8% | 5.0% | 44.9% | 94.7% | 20.9% | 24.1% |
| `kubernetes/kubernetes` (native Prow `OWNERS`) | 393 / 556 | 5.88 | 23 $\to$ 9 | 71.5% | 0.8% | 3.5% | 45.9% | 0.1% | 0.6% |
| `kubernetes-sigs/cluster-api` (native Prow `OWNERS`) | 352 / 457 | 6.70 | 10 $\to$ 10 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `knative/serving` (native Prow; 1-team control) | 302 / 580 | 4.68 | 8 $\to$ 8 | 100.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| *Counterfactual:* `vllm / envoy / airflow` (pattern-union) | — | — | 4$\to$1 / 6$\to$2 / 7$\to$7 | 46.3 / 45.7 / 83.9% | 39.2 / 34.2 / 4.2% | 88.4 / 83.5 / 40.0% | 97.9 / 94.9 / 94.7% | 47.8 / 28.4 / 19.4% | 53.1 / 35.6 / 22.1% |
| *Counterfactual:* `vllm / envoy / airflow` (+root inherit) | — | — | 84 / 21 / 74 | 100.0 / 99.7 / 100.0% | 0.0 / 0.0 / 0.0% | 0.0 / 0.0 / 0.0% | 0.0 / 0.0 / 0.0% | 0.0 / 0.0 / 0.0% | 0.0 / 0.0 / 0.0% |
| *Counterfactual:* `kubernetes` (leaf-only `OWNERS`) | 393 / 556 | 5.88 | 10 $\to$ 0 | 42.0% | 23.3% | 69.4% | 76.5% | 16.6% | 23.5% |
| *Counterfactual:* `cluster-api` (leaf-only `OWNERS`) | 352 / 457 | 6.70 | 10 $\to$ 3 | 86.6% | 5.8% | 64.9% | 64.9% | 18.3% | 24.4% |

### 2. Seven-arm budget-matched QA ablation (Suite A: 5 seeds `101..105`, $N=150$; Suite B: `MultiHop-RAG`, $N=80$)

| Model | Arm | Suite A Acc. (95% CI) | Suite A Unmarked Err. (A/F) | Suite A Tok. / Time | `MultiHop-RAG` Acc. (95% CI) | `MultiHop-RAG` Mean Chars / Q-Tok / Tot-Tok / Time |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | `Isolated-Full` | 86.7% [80.8, 92.5] | 16 / 48 | 1.00x / 1.00x | 70.0% [58.3, 81.7] | 15940c / 1.00x / 1.00x / 201.3s |
| `Qwen3.5-4B` | `Mono-Lattice` | 89.2% [83.3, 94.2] | 24 / 62 | 1.91x / 3.79x | 55.0% [41.7, 68.3] | 5008c / 0.34x / 1.25x / 822.5s |
| `Qwen3.5-4B` | `LMF-Summary` | 74.2% [65.8, 81.7] | 35 / 63 | 1.33x / 1.89x | 28.3% [16.7, 40.0] | 968c / 0.11x / 0.22x / 149.0s |
| `Qwen3.5-4B` | `LMF-BM25` | 83.3% [76.7, 90.0] | 9 / 54 | 1.15x / 1.25x | 56.7% [43.3, 68.3] | 4740c / 0.36x / 0.36x / 75.2s |
| `Qwen3.5-4B` | `LMF-CLP-NoGate` | 91.7% [86.7, 96.7] | 18 / 51 | 1.45x / 1.20x | 70.0% [58.3, 81.7] | 4782c / 0.38x / 0.46x / 104.3s |
| `Qwen3.5-4B` | `Isolated-Full+Gate` | 79.2% [71.7, 86.7] | 8 / 0 | 1.62x / 1.83x | 15.0% [6.7, 23.3] | 15952c / 1.46x / 1.46x / 668.2s |
| `Qwen3.5-4B` | `LMF-CLP` | 82.5% [75.8, 89.2] | 8 / 0 | 2.04x / 2.08x | 6.7% [1.7, 13.3] | 4782c / 0.65x / 0.73x / 653.7s |
| `Qwen3.5-9B` | `Isolated-Full` | 85.8% [79.2, 91.7] | 18 / 46 | 1.00x / 1.00x | 71.7% [60.0, 83.3] | 15940c / 1.00x / 1.00x / 252.2s |
| `Qwen3.5-9B` | `Mono-Lattice` | 82.5% [75.0, 89.2] | 31 / 45 | 2.06x / 4.93x | 68.3% [56.7, 80.0] | 5217c / 0.34x / 1.26x / 2149.1s |
| `Qwen3.5-9B` | `LMF-Summary` | 78.3% [70.0, 85.8] | 33 / 60 | 1.52x / 2.74x | 13.3% [5.0, 21.7] | 1153c / 0.12x / 0.22x / 212.2s |
| `Qwen3.5-9B` | `LMF-BM25` | 71.7% [63.3, 80.0] | 24 / 59 | 1.14x / 1.12x | 58.3% [45.0, 71.7] | 4740c / 0.36x / 0.36x / 108.1s |
| `Qwen3.5-9B` | `LMF-CLP-NoGate` | 91.7% [85.8, 95.8] | 11 / 56 | 1.41x / 1.02x | 66.7% [55.0, 78.3] | 4790c / 0.38x / 0.46x / 142.8s |
| `Qwen3.5-9B` | `Isolated-Full+Gate` | 87.5% [81.7, 93.3] | 4 / 1 | 1.65x / 2.22x | 10.0% [3.3, 18.3] | 15952c / 1.69x / 1.69x / 1033.7s |
| `Qwen3.5-9B` | `LMF-CLP` | 94.2% [90.0, 98.3] | 0 / 0 | 2.00x / 2.22x | 18.3% [10.0, 28.3] | 4790c / 0.66x / 0.74x / 758.3s |

## Reproducing everything

```bash
pip install -e ".[dev,mlx]"

# 1. Evaluate 720 merged PRs across 6 repos (CODEOWNERS vs Prow OWNERS) + lease churn & 3,000 timing probes
python experiments/exp1_codeowners_trace.py

# 2. Run 5-seed Suite A (150 queries) + 80-query external MultiHop-RAG across Qwen3.5-4B & 9B
python experiments/exp2_full_overhaul_mlx.py --seeds 101 102 103 104 105 --out experiments/results/exp2_overhaul_results.json

# 3. Export verified LaTeX macros, generate vector figures, and compile PDFs
./paper/build_paper.sh
```

## License

MIT. See [LICENSE](LICENSE).
