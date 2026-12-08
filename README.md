# LMF-CLP: Permission-Factored Context Ledgers

Studying how cross-user per-document caching (**Lazy-Meet Factoring**, LMF) separates from span-addressed multi-document verification (**Context Ledgers**, CLP) when teammates with different permissions query an internal codebase or runbook corpus.

Working paper: **[`paper/main_preprint.pdf`](paper/main_preprint.pdf)** (*Permission-Factored Context Ledgers: Separating Cross-User Cache Sharing from Verified Multi-Document QA*).

## What this repository tests

Standard enterprise RAG systems already chunk and embed each file once and filter results by user permissions at query time ("security trimming"), which works well whenever per-file indexing is cheap (such as local AST or YAML parsing). Cross-user caching only matters computationally when per-document preprocessing itself calls an LLM (such as extracting structured claims from prose logs or summaries) and must handle live revocations without timing leaks:

1. **Multi-file intersection labels fragment reuse.** Any cached artifact computed jointly from $k$ files can safely be served only to users allowed to read *all* $k$ files (the ACL intersection). Under synthetic permission policies overlaid on 102 multi-file GitHub PRs, once 30% of files are participant-restricted, 74.9% of multi-file intersections shrink to $\le 3$ readers. Compressing intersection labels into unions of whole named groups cannot widen that audience because every valid cover is a subset of the intersection.
2. **Short per-file prose summaries lose exact values.** Caching one 75-word LLM summary per file (`LMF-Summary`) preserves single-file sharing and cuts tokens (`0.59x`–`0.65x`), but drops secondary constants and older-vs.-newer log updates, lowering multi-file QA accuracy to `16.7%` on `Qwen3.5-4B` and `9.2%` on `Qwen3.5-9B`.

**LMF-CLP** pairs two simple pieces so we can measure each one independently:

- **Pre-cache permission check and scoped `(p, d)` epoch leases (`src/lmf_clp/acl.py`, `src/lmf_clp/store.py`):** Every read checks permissions across all requested files (without stopping early) before consulting any artifact table. Unauthorized, missing, deleted, and revoked reads return the same `Refused("refused")` error with `0` cache lookups. Leases (`30s` default) are keyed by `(user, doc_id)` and renew in $O(1)$ using scoped `(e_t(p), e_t(d))` version counters so unrelated permission edits elsewhere in a large organization do not invalidate unaffected leases.
- **Span-addressed ledgers and deterministic quote-and-arithmetic checking (`src/lmf_clp/ledger.py`, `src/lmf_clp/verify.py`):** Python and YAML files are parsed deterministically into line-addressed spans and attribute claims; prose Markdown logs use a one-time LLM extraction pass that keeps a claim only if its cited quote appears verbatim in the file. Merging $k$ ledgers at read time is a zero-token set union (`< 0.2 ms` on CPU) with supersession ordering. A deterministic checker verifies verbatim quotes and simple two-operand decimal arithmetic (with at most one retry), abstaining or flagging an `unverified_guess` when checks fail.

## Quick start

The core library (`lmf_clp`) uses only the Python standard library (Python 3.12+) and makes no network calls.

```bash
git clone https://github.com/mahimn01/lmf-clp.git
cd lmf-clp
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Minimal library example:

```python
from lmf_clp import (
    ArtifactRegistry,
    ArtifactSpec,
    InMemoryAcl,
    LmfStore,
    Refused,
    build_document_ledger,
)
from lmf_clp.ledger import MergedLedgerView, join_document_ledgers, select_working_window

acl = InMemoryAcl()
acl.add_user("alice", {"eng", "payments"})
acl.add_user("bob", {"eng"})
acl.set_doc_acl("payments/limits.py", {"payments"})
acl.set_doc_acl("payments/policy.yaml", {"eng"})

registry = ArtifactRegistry([
    ArtifactSpec(
        kind="clp_ledger",
        compute=lambda _k, d, v, txt: build_document_ledger(d, v, txt).to_bytes(),
        join=join_document_ledgers,
    )
])
store = LmfStore(acl=acl, registry=registry, lease_s=30.0)
store.put_document("payments/limits.py", "HARD_TIMEOUT_MS = 1850\nRETRY_BACKOFF_MS = 420\n", precompute=False)
store.put_document("payments/policy.yaml", "SLA_CEILING_MS: 2600\n", precompute=False)

# Alice is allowed to read both files: per-file ledgers are built once and joined with 0 LLM tokens
res = store.query("alice", ["payments/limits.py", "payments/policy.yaml"], kind="clp_ledger")
view = MergedLedgerView.from_bytes(res.payload)
win = select_working_window(view, "What is `payments.policy.SLA_CEILING_MS` minus `payments.limits.HARD_TIMEOUT_MS`?")
print(win.formatted_context)

# Bob is not in "payments": refused before any artifact-cache lookup
try:
    store.query("bob", ["payments/limits.py", "payments/policy.yaml"], kind="clp_ledger")
except Refused as err:
    print("bob:", err)  # bob: refused

# Revoking Alice drops only her lease; shared components remain cached for remaining readers
acl.revoke_membership("alice", "payments")
```

## Summary of findings (and where the prototype breaks)

### 1. Overlaid PR traces, scoped-epoch churn, and refusal timing (`experiments/exp1_real_acl_trace.py`)

- **Audience fragmentation (102 multi-file PRs from `ml-explore/mlx` and `nautechsystems/nautilus_trader` + overlaid synthetic ACL policies, plus 165 synthetic 10,000-user runs across 5 seeds):** Under `Subsystem-Scoped` (~30% participant-restricted test/config files), multi-file ACL intersections fall to $\le 3$ readers on `74.88%` of queries; per-file factoring lowers narrow-audience work to `45.56%` at $\rho = 0.15$ (`40.26%` at $\rho_{\text{store}} = 0$).
- **Scoped vs. global epochs under 10,000-user churn:** After 200 user revocations and 50 document-ACL edits during a 30s lease window, a single global epoch renews `0.0%` of expired leases in $O(1)$, whereas scoped `(e_t(p), e_t(d))` counters renew `86.8%` of unaffected leases in $O(1)$ with `0` false grants.
- **Measured refusal timing:** Across 3,000 interleaved refusal probes, refusing a hot cached restricted file (`1.394 us`) vs. a cold uncached restricted file (`1.387 us`) differs by `6 ns` (Welch's $t = 0.89, p = 0.37$, `0.011` bits MI), avoiding >100 ms cache-hit timing signals. Refusing a nonexistent file ID averages `1.466 us` (`79 ns` slower due to Python dictionary miss paths).

### 2. Confirmatory multi-model evaluation (`seed=20261208`, Apple M5 Pro)

To separate cross-user caching from structured span selection and verification, we compare `LMF-CLP` against **`Isolated-CLP`** (each user builds and keeps private CLP ledgers with no cross-user sharing) on a fresh out-of-sample confirmatory seed (`seed=20261208`, 144 multi-file queries + 20 security probes):

| Model | Arm | Ans. Acc. | Coverage (Allowed) | Unmarked Wrong (Allowed / Forced) | Labelled Guesses (Forced) | Ingest / Total LLM Tokens | Wall Time (Rel.) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B-4bit` | `Isolated-Full` | 76.7% | 73.6% | 14 / 47 | 0 | 0 / 105.2k (1.00x) | 263.4s (1.00x) |
| `Qwen3.5-4B-4bit` | `Mono-Lattice` | 21.7% | 19.4% | 2 / 90 | 0 | 0 / 95.0k (0.90x) | 350.2s (1.33x) |
| `Qwen3.5-4B-4bit` | `LMF-Summary` | 16.7% | 15.3% | 2 / 105 | 0 | 13.0k / 62.2k (0.59x) | 224.4s (0.85x) |
| `Qwen3.5-4B-4bit` | `LMF-CLP-NoGate` | 97.5% | 83.3% | 3 / 28 | 0 | 2.9k / 72.2k (0.69x) | 145.0s (0.55x) |
| `Qwen3.5-4B-4bit` | `Isolated-CLP` | 92.5% | 77.8% | 1 / 1 | 29 | 16.5k / 114.1k (1.08x) | 837.1s (3.18x) |
| `Qwen3.5-4B-4bit` | **`LMF-CLP`** | **92.5%** | **77.8%** | **1 / 1** | **29** | **2.9k / 100.6k (0.96x)** | **680.0s (2.58x)** |
| `Qwen3.5-9B-4bit` | `Isolated-Full` | 85.8% | 83.3% | 17 / 41 | 0 | 0 / 105.2k (1.00x) | 312.4s (1.00x) |
| `Qwen3.5-9B-4bit` | `Mono-Lattice` | 16.7% | 16.7% | 4 / 57 | 0 | 0 / 95.0k (0.90x) | 592.9s (1.90x) |
| `Qwen3.5-9B-4bit` | `LMF-Summary` | 9.2% | 14.6% | 10 / 116 | 0 | 13.6k / 68.4k (0.65x) | 240.0s (0.77x) |
| `Qwen3.5-9B-4bit` | `LMF-CLP-NoGate` | 99.2% | 83.3% | 1 / 26 | 0 | 3.0k / 72.2k (0.69x) | 179.6s (0.58x) |
| `Qwen3.5-9B-4bit` | `Isolated-CLP` | 100.0% | 83.3% | 0 / 0 | 24 | 16.8k / 109.3k (1.04x) | 638.2s (2.04x) |
| `Qwen3.5-9B-4bit` | **`LMF-CLP`** | **100.0%** | **83.3%** | **0 / 0** | **24** | **3.0k / 95.4k (0.91x)** | **539.5s (1.73x)** |

Key takeaways:
- **Accuracy comes from CLP; prose-ingestion savings come from LMF:** `Isolated-CLP` and `LMF-CLP` achieve identical accuracy (`0.0 pp` difference). Cross-user caching reduces LLM prose-ingestion tokens by `5.6x` (`16.5k -> 2.9k` on 4B; `16.8k -> 3.0k` on 9B), trimming total end-to-end tokens by `12%`–`13%`.
- **Latency and abstention tradeoffs:** Requiring JSON citations and up to one retry increases query wall time to `1.73x` (9B) and `2.58x` (4B) relative to `Isolated-Full`, and causes `6.7%` abstention on answerable 4B queries (`92.5%` vs. `97.5%` for `LMF-CLP-NoGate`) in exchange for flagging unverified forced responses.

### 3. Out-of-template 60-query stress suite (`seed=20261208`, untuned)

Evaluating the untouched system outside the core benchmark templates shows both where multi-reader prose sharing helps and where the prototype breaks:
- **Untagged multi-paragraph English prose (`n = 24`, zero `[seq=n]` or `key = val` lines, 6 teammates/subsystem):** `100.0%` accuracy on both 4B and 9B (vs. `83.3%` and `75.0%` for `Isolated-Full`), with `6.0x` fewer prose-ingestion tokens (`10.5k -> 1.8k`).
- **Plain-English queries over `UPPER_SNAKE_CASE` code without backticks (`n = 12`):** `0.0%` on `LMF-CLP` (vs. `66.7%` `Isolated-Full`) because regex word splitting leaves underscore-joined identifiers unsplit and retrieves unrelated spans, leading to abstention.
- **Three-operand arithmetic (`n = 12`, `a - b + c`):** `0.0%` on `LMF-CLP` (vs. `58.3%` on 9B `LMF-CLP-NoGate`) because the two-operand `{a, b, a+b, a-b}` checker rejects three-operand results.
- **Out-of-heuristic missing settings (`n = 12`, edit distance $\ge 6$, zero warning certificates):** `100.0%` abstention in allowed mode; `4` (4B) and `8` (9B) unmarked forced guesses when no backticked target list is present (vs. `32` and `30` in `Isolated-Full`).

## Audit trail and reproducing everything

All historical and confirmatory artifacts—[`experiments/PREREG_STAGEB.md`](experiments/PREREG_STAGEB.md), [`experiments/PREREG_STAGEB_AMENDMENT_1.md`](experiments/PREREG_STAGEB_AMENDMENT_1.md), `exp2_stageb_results.json` (archived v1 bracket-lookup bug), `exp2_stageb_amended.json` (`seed=20261206`), and `exp2_confirmatory_s20261208.json` (fresh confirmatory `seed=20261208` + `Isolated-CLP` + `Stress-60`)—are committed in `experiments/results/`.

```bash
pip install -e ".[dev,mlx]"

# 1. Run Experiment 1 (overlaid PR trace + 10k-user scoped-epoch churn + 3,000 refusal-timing probes)
python experiments/exp1_real_acl_trace.py

# 2. Run Experiment 2 confirmatory benchmark + 60-query stress suite on Qwen3.5-4B and Qwen3.5-9B
python experiments/exp2_confirmatory_and_stress.py --seed 20261208 --out experiments/results/exp2_confirmatory_s20261208.json

# 3. Export verified LaTeX macros, regenerate vector figures, and compile preprint + anonymous PDFs
./paper/build_paper.sh
```

## License

MIT. See [LICENSE](LICENSE).
