# LMF-CLP: Permission-Factored Context Ledgers

Studying multi-source audience collapse in governed multi-user agent memory, and comparing per-document representations (`LMF-Summary`, `LMF-BM25`, and `LMF-CLP` with/without deterministic quote-and-expression auditing) under matched context budgets.

Working paper (6-page main body + appendix): **[`paper/main_preprint.pdf`](paper/main_preprint.pdf)** (*Permission-Factored Context Ledgers: Avoiding Audience Collapse in Multi-Document Agent Memory*).

## What this repository studies

Recent shared-memory frameworks for enterprise agents (`MAP-Graph`, `AkasicMEM`, `Collaborative Memory`) synthesize derived memories across multiple source files and restrict each derived entry to the **intersection** of its sources' access lists. Using committed review-ownership rosters (not read ACLs) as observable proxies for subsystem boundaries, we measure how much cross-user sharing survives under multi-source intersections across different repository governance models, and test whether caching strictly one artifact per `(document, version)` (**Lazy-Meet Factoring**, LMF) sacrifices multi-document QA accuracy:

1. **Audience collapse across 720 real merged PRs under native `CODEOWNERS` vs. Prow `OWNERS` (`experiments/exp1_codeowners_trace.py`):** Replaying 120 merged multi-file pull requests per repository across six public codebases under their native ownership rules shows that collapse depends on whether rules inherit parent groups:
   - **Non-inheriting GitHub `CODEOWNERS`** (`vllm-project/vllm`, `envoyproxy/envoy`, `apache/airflow`, where the last matching rule wins): multi-file intersections restrict `44.9%–91.6%` of arity-weighted work to $\le 3$ engineers (`5.0%–45.8%` of PRs have zero shared owners). Factoring cached state per document behind Zanzibar-style scoped `(p, d)` consistency leases lowers narrow work to `20.9%–53.6%` at zero join cost (and would lower it to `24.1%–58.5%` at join-to-build cost ratio $\rho = 0.15$).
   - **Ancestor-inheriting Kubernetes Prow `OWNERS`** (`kubernetes/kubernetes`, `kubernetes-sigs/cluster-api`, and single-team `knative/serving`, where ancestor `OWNERS` cascade downward unless `no_parent_owners: true` opts out): cascading root approvers keep narrow work at `0.0%–3.5%` (`23 -> 9` median on Kubernetes), jumping to `64.9%–69.4%` in the multi-SIG repositories when ancestor inheritance is disabled (leaf-only sensitivity).
2. **Matched-budget multi-document QA across 5-seed code/postmortems and external `MultiHop-RAG` (`experiments/exp2_full_overhaul_mlx.py`):** Sharing the same sub-tokenized Okapi BM25 ranker and matched character budgets across 7 arms on `Qwen3.5-4B-4bit` and `Qwen3.5-9B-4bit`:
   - **Per-document artifacts vs. tuple memory:** On both benchmarks, per-document retrieval (`LMF-BM25` or `LMF-CLP-NoGate`) matches or outperforms tuple-intersection `Mono-Lattice` digests without multi-file audience collapse.
   - **5-seed template-free code, YAML, and untagged superseding postmortems (150 queries across seeds `101..105`, 30/category, zero backticks, zero `[seq=n]` tags):** `LMF-CLP-NoGate` leads `LMF-BM25` significantly on `Qwen3.5-9B` (`91.7%` `[85.8, 95.8]` vs. `71.7%` `[63.3, 80.0]`, Holm $p = 5.8 \times 10^{-4}$), with overlapping intervals on `4B` (`91.7%` `[86.7, 96.7]` vs. `83.3%` `[76.7, 90.0]`, Holm $p = 0.166$). That gap comes almost entirely from self-overwriting postmortems (`100.0%` vs. `33.3%` on 9B), which the ingestion pass is built to detect.
   - **External `MultiHop-RAG` news benchmark (Tang & Yang, COLM 2024; 80 queries: 60 answerable + 20 null across 27 shared articles at matched ~4,740–4,790 char budgets):** `LMF-BM25` (`56.7%` on 4B, `58.3%` on 9B at `0.36x` tokens and `0` ingestion cost) and `LMF-CLP-NoGate` (`70.0%` on 4B, `66.7%` on 9B at `0.38x` query / `0.46x` total tokens) both approach `Isolated-Full` (`70.0%`, `71.7%`) and beat `Mono-Lattice` (`28.3%`, `18.3%`).
   - **Optional deterministic quote-and-expression gate (`+Gate`):** Useful primarily in forced-answer mode on technical specs (`48–51 -> 0` forced unmarked errors on 4B; `46–56 -> 0–1` on 9B at `~2x` latency), while unsuitable for free-form journalism (`6.7%–18.3%` on `MultiHop-RAG`).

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

### 1. Native `CODEOWNERS` vs. Prow `OWNERS` trace (720 merged multi-file PRs)

All narrow-work columns ($\le 3$ engineers) use identical arity weighting so $M_2(\rho) = (M_1 + \rho M_{\mathrm{mono}})/(1+\rho)$ holds identically:

| Repository (Ownership Semantics) | Files ($k \le 15$ / Raw) | Mean $k$ | Median Aud. (Doc $\to$ Meet) | Empty Meet | Mono. $M_{\mathrm{mono}}$ | Named-Team Cover | LMF $M_1$ ($\rho=0$) | LMF $M_2$ ($\rho=0.15$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vllm-project/vllm` (native `CODEOWNERS`) | 534 / 638 | 5.47 | 3 $\to$ 0 | 45.8% | 91.6% | 97.9% | 53.6% | 58.5% |
| `envoyproxy/envoy` (native `CODEOWNERS`) | 661 / 835 | 8.66 | 6 $\to$ 2 | 34.2% | 83.5% | 94.9% | 29.4% | 36.4% |
| `apache/airflow` (native `CODEOWNERS`) | 435 / 493 | 5.29 | 7 $\to$ 5 | 5.0% | 44.9% | 94.7% | 20.9% | 24.1% |
| `kubernetes/kubernetes` (native Prow `OWNERS`) | 393 / 556 | 5.88 | 23 $\to$ 9 | 0.8% | 3.5% | 45.9% | 0.1% | 0.6% |
| `kubernetes-sigs/cluster-api` (native Prow `OWNERS`) | 352 / 457 | 6.70 | 10 $\to$ 10 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `knative/serving` (native Prow; 1-team control) | 302 / 580 | 4.68 | 8 $\to$ 8 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| *Sensitivity:* `kubernetes` (leaf-only `OWNERS`) | 393 / 556 | 5.88 | 10 $\to$ 0 | 23.3% | 69.4% | 76.5% | 16.6% | 23.5% |
| *Sensitivity:* `cluster-api` (leaf-only `OWNERS`) | 352 / 457 | 6.70 | 10 $\to$ 3 | 5.8% | 64.9% | 64.9% | 18.3% | 24.4% |

### 2. Seven-arm matched-budget QA ablation (Suite A: 5 seeds `101..105`, $N=150$; Suite B: `MultiHop-RAG`, $N=80$)

| Model | Arm | Suite A Acc. (95% CI) | Suite A Unmarked Err. (A/F) | Suite A Tok. / Time | `MultiHop-RAG` Acc. (95% CI) | `MultiHop-RAG` Q-Tok / Tot-Tok / Time |
|---|---|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | `Isolated-Full` | 86.7% [80.8, 92.5] | 16 / 48 | 1.00x / 1.00x | 70.0% [58.3, 81.7] | 1.00x / 1.00x / 201.3s |
| `Qwen3.5-4B` | `Mono-Lattice` | 89.2% [83.3, 94.2] | 24 / 62 | 1.91x / 3.79x | 28.3% [16.7, 40.0] | 0.09x / 0.40x / 441.9s |
| `Qwen3.5-4B` | `LMF-Summary` | 74.2% [65.8, 81.7] | 35 / 63 | 1.33x / 1.89x | 28.3% [16.7, 40.0] | 0.11x / 0.22x / 149.0s |
| `Qwen3.5-4B` | `LMF-BM25` | 83.3% [76.7, 90.0] | 9 / 54 | 1.15x / 1.25x | 56.7% [43.3, 68.3] | 0.36x / 0.36x / 75.2s |
| `Qwen3.5-4B` | `LMF-CLP-NoGate` | 91.7% [86.7, 96.7] | 18 / 51 | 1.45x / 1.20x | 70.0% [58.3, 81.7] | 0.38x / 0.46x / 104.3s |
| `Qwen3.5-4B` | `Isolated-Full+Gate` | 79.2% [71.7, 86.7] | 8 / 0 | 1.62x / 1.83x | 15.0% [6.7, 23.3] | 1.46x / 1.46x / 668.2s |
| `Qwen3.5-4B` | `LMF-CLP` | 82.5% [75.8, 89.2] | 8 / 0 | 2.04x / 2.08x | 6.7% [1.7, 13.3] | 0.65x / 0.73x / 653.7s |
| `Qwen3.5-9B` | `Isolated-Full` | 85.8% [79.2, 91.7] | 18 / 46 | 1.00x / 1.00x | 71.7% [60.0, 83.3] | 1.00x / 1.00x / 252.2s |
| `Qwen3.5-9B` | `Mono-Lattice` | 82.5% [75.0, 89.2] | 31 / 45 | 2.06x / 4.93x | 18.3% [8.3, 28.3] | 0.09x / 0.40x / 585.9s |
| `Qwen3.5-9B` | `LMF-Summary` | 78.3% [70.0, 85.8] | 33 / 60 | 1.52x / 2.74x | 13.3% [5.0, 21.7] | 0.12x / 0.22x / 212.2s |
| `Qwen3.5-9B` | `LMF-BM25` | 71.7% [63.3, 80.0] | 24 / 59 | 1.14x / 1.12x | 58.3% [45.0, 71.7] | 0.36x / 0.36x / 108.1s |
| `Qwen3.5-9B` | `LMF-CLP-NoGate` | 91.7% [85.8, 95.8] | 11 / 56 | 1.41x / 1.02x | 66.7% [55.0, 78.3] | 0.38x / 0.46x / 142.8s |
| `Qwen3.5-9B` | `Isolated-Full+Gate` | 87.5% [81.7, 93.3] | 4 / 1 | 1.65x / 2.22x | 10.0% [3.3, 18.3] | 1.69x / 1.69x / 1033.7s |
| `Qwen3.5-9B` | `LMF-CLP` | 94.2% [90.0, 98.3] | 0 / 0 | 2.00x / 2.22x | 18.3% [10.0, 28.3] | 0.66x / 0.74x / 758.3s |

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
