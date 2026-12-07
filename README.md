# LMF-CLP: Permission-Factored Context Ledgers

Share multi-document LLM indexing across users with different permissions without leaking restricted files or losing exact values.

Paper preprint: **[`paper/main_preprint.pdf`](paper/main_preprint.pdf)** (*Permission-Factored Context Ledgers: Lazy-Meet Memoization and Compositional Verification for Multi-Principal LLM Serving*).

## The idea in plain words

When teammates or agents query an internal codebase, they repeatedly ask questions across overlapping tuples of access-controlled files (`limits.py`, `policy.yaml`, `ops_log.md`). Caching derived context across users hits two failure modes:

1. **Monolithic intersection caches fragment.** A cached artifact built jointly from $k$ files can only be served to principals allowed to read *every* input file (the ACL intersection). Once 25% to 30% of files are restricted, multi-file intersections shrink to tiny audiences and the shared cache degrades toward per-user isolation. Rounding intersections down to org-group covers cannot widen the sound audience because every valid cover is a subset of the intersection.
2. **Naive per-file summary factoring loses precision.** Lazy-Meet Factoring (LMF) indexes each `(document, version)` once under that single file's wide ACL and combines pieces at read time. When each piece is a standard LLM prose summary (`LMF-Summary`), token cost drops (`0.60x` to `0.66x`), but secondary constants, cross-file comparisons, and log sequence updates are lost, dropping multi-document accuracy to `14.2%` on `Qwen3.5-4B` and `18.3%` on `Qwen3.5-9B`.

**LMF-CLP** makes per-document factoring exact:

- **Gate before any cache (`src/lmf_clp/store.py`):** Every read checks entitlement across all requested documents (with no early exit) *before* touching any shared cache. Unauthorized, unknown, deleted, and revoked reads raise the same `Refused("refused")` error with `0` shared-cache lookups. Epoch-bounded leases (`30s` default) drop immediately on push revocation and bound staleness if a push is lost.
- **Content-addressed per-file ledgers (`src/lmf_clp/ledger.py`):** Each `(document, version)` is indexed once under its own ACL into Merkle-committed AST, YAML, and operational-note spans plus verbatim-quoted claims. Joining $k$ ledgers at read time is an exact, zero-token deterministic union (`rho_store = 0`) that tracks superseded log entries (`[seq=1]` -> `[seq=2]`), assigns short window aliases (`@1..@m`), and prepends an `ADDRESS-MISS CERTIFICATE` when a queried identifier is absent or close to a near-miss symbol.
- **Compositional verification gate (`src/lmf_clp/verify.py`):** Checks that cited aliases belong to entitled non-superseded spans, quotes appear verbatim, every queried target is witnessed, and numeric or boolean answers match exact `Decimal` arithmetic over the quoted operands (with at most one targeted repair pass).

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

# Alice is entitled to both files: per-file ledgers are computed once and joined with 0 LLM tokens
res = store.query("alice", ["payments/limits.py", "payments/policy.yaml"], kind="clp_ledger")
view = MergedLedgerView.from_bytes(res.payload)
win = select_working_window(view, "What is `payments.policy.SLA_CEILING_MS` minus `payments.limits.HARD_TIMEOUT_MS`?")
print(win.formatted_context)

# Bob is not in "payments": refused before any shared-cache lookup
try:
    store.query("bob", ["payments/limits.py", "payments/policy.yaml"], kind="clp_ledger")
except Refused as err:
    print("bob:", err)  # bob: refused

# Revoking Alice drops only her lease; shared components remain cached for entitled teammates
acl.revoke_membership("alice", "payments")
```

## Results

### 1. Real PR co-access trace and 10,000-user scaling sweep

Evaluated on 102 multi-file merged pull requests (207 entitled multi-file queries, 386 files, 66 contributors/reviewers, mean tuple size `k = 4.39`) from `ml-explore/mlx` and `nautechsystems/nautilus_trader`, alongside a 5-seed, 10,000-principal organizational sweep (`<= 3` readers counts as narrow work; `< 50%` passes the sharing falsifier):

| Workload / ACL Policy | Monolithic Meet | Group Cover (Arm B) | Single-Doc Floor (`M1`) | LMF `M2` (`rho=0.15`) | Compute vs. Per-User (`rho=0.15` / `0.00`) | Compute vs. Monolithic (`rho=0.15` / `0.00`) |
|---|---:|---:|---:|---:|---:|---:|
| PR Trace: Open-Core (~15% private) | 42.51% | 42.51% | 24.53% | 27.79% | 0.539x / 0.450x | 0.910x / 0.760x |
| PR Trace: Subsystem-Scoped (~30% private) | 74.88% | 74.88% | 40.26% | **45.56%** | 0.539x / 0.450x | 0.910x / 0.760x |
| PR Trace: Least-Privilege (~45% private) | 74.88% | 74.88% | 40.48% | **45.75%** | 0.539x / 0.450x | 0.910x / 0.760x |
| 10k-User Sweep: 5% private docs | 40.8% | 68.0% | 4.5% | 10.3% | 0.14x | 0.39x |
| 10k-User Sweep: 30% private docs | 59.3% | 75.7% | 21.9% | **27.5%** | 0.19x | 0.42x |
| 10k-User Sweep: 60% private docs (floor) | 81.3% | 88.0% | 50.9% | 55.1% | 0.31x | 0.46x |

### 2. Live multi-model MLX benchmark (Apple M5 Pro, `seed=20261206`)

144 multi-document queries across 32 files and 60 principals (120 answerable lookups, cross-file differences/sums, boolean checks, and post-edit `v1 -> v2` queries, plus 24 near-miss unanswerable queries) and 20 unauthorized / revocation probes:

| Model | Arm | Answerable Acc. | Cross-Doc Arithmetic | Post-Edit (`v=2`) | Unlabelled Wrong (Allowed / Forced) | Total LLM Tokens (Rel.) | Leaks / Refused Cache Lookups |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B-4bit` | `Isolated-Full` | 67.5% | 62.5% | 87.5% | 29 / 62 | 105,220 (1.00x) | 0 / 0 |
| `Qwen3.5-4B-4bit` | `Mono-Lattice` | 25.0% | 17.5% | 0.0% | 2 / 97 | 95,042 (0.90x) | 0 / 0 |
| `Qwen3.5-4B-4bit` | `LMF-Summary` | 14.2% | 27.5% | 0.0% | 2 / 110 | 62,902 (0.60x) | 0 / 0 |
| `Qwen3.5-4B-4bit` | `LMF-CLP-NoGate` | 95.0% | 85.0% | 100.0% | 6 / 32 | 72,220 (0.69x) | 0 / 0 |
| `Qwen3.5-4B-4bit` | **`LMF-CLP`** | **98.3%** | **95.0%** | **100.0%** | **0 / 0** | **96,282 (0.92x)** | **0 / 0** |
| `Qwen3.5-9B-4bit` | `Isolated-Full` | 94.2% | 82.5% | 100.0% | 7 / 34 | 105,202 (1.00x) | 0 / 0 |
| `Qwen3.5-9B-4bit` | `Mono-Lattice` | 13.3% | 20.0% | 0.0% | 4 / 49 | 95,075 (0.90x) | 0 / 0 |
| `Qwen3.5-9B-4bit` | `LMF-Summary` | 18.3% | 32.5% | 0.0% | 8 / 108 | 68,973 (0.66x) | 0 / 0 |
| `Qwen3.5-9B-4bit` | `LMF-CLP-NoGate` | 97.5% | 92.5% | 100.0% | 3 / 27 | 72,256 (0.69x) | 0 / 0 |
| `Qwen3.5-9B-4bit` | **`LMF-CLP`** | **100.0%** | **100.0%** | **100.0%** | **0 / 0** | **94,817 (0.90x)** | **0 / 0** |

## Scope and disclosures

- **What is real vs. overlaid:** Experiment 1 uses real merged PR file tuples and contributor/reviewer graphs from `ml-explore/mlx` and `nautechsystems/nautilus_trader` (`experiments/data/real_github_prs.json`), overlaid with three explicit repository ACL policies because public GitHub repos have no private file ACLs. Experiment 2 runs real local 4-bit `Qwen3.5-4B` and `Qwen3.5-9B` inference on MLX over procedurally seeded Python, YAML, and Markdown runbooks (`seed=20261206`) so pretraining memorization cannot guess constants.
- **Pre-registration audit trail:** Both the frozen protocol ([`experiments/PREREG_STAGEB.md`](experiments/PREREG_STAGEB.md)), the post-freeze `@1..@m` span-alias interface fix ([`experiments/PREREG_STAGEB_AMENDMENT_1.md`](experiments/PREREG_STAGEB_AMENDMENT_1.md)), the archived v1 output (`exp2_stageb_results.json`), and the amended output (`exp2_stageb_amended.json`) are committed in `experiments/results/`.
- **Boundaries:** LMF cannot beat the single-document privacy floor (`M1`): when more than half of individual files have 3 or fewer readers (such as the 60% private-document row above), no sound cross-user cache achieves wide sharing. Pre-cache gating blocks timing leaks to unentitled users, while mutually entitled co-readers can still observe fast tier-2 composite hits unless responses are padded.

## Reproducing the experiments and paper

```bash
# Install Apple Silicon MLX + plotting extras
pip install -e ".[dev,mlx]"

# 1. Re-run Experiment 1 (real PR co-access trace)
python experiments/exp1_real_acl_trace.py

# 2. Re-run Experiment 2 (live Qwen3.5-4B and Qwen3.5-9B evaluation on MLX)
python experiments/exp2_stageb_mlx.py --out experiments/results/exp2_stageb_amended.json

# 3. Export LaTeX metric macros, regenerate vector figures, and compile PDFs (requires tectonic)
./paper/build_paper.sh
```

## Repository layout

- `src/lmf_clp/` - Core ACL provider, two-tier LMF store with epoch leases, content-addressed ledger parser/joiner, compositional verifier, and MLX engine.
- `tests/test_invariants.py` - Property and adversarial tests for group-cover bounds, zero-lookup refusals, push vs. lost-push lease staleness, version purges, and compositional verification.
- `experiments/` - Pre-registrations, PR trace data, MLX evaluation harness, figure scripts, and JSON results.
- `paper/` - LaTeX source (`main.tex`), bibliography (`references.bib`), auto-generated metrics (`stageb_metrics.tex`), build script, and compiled preprint (`main_preprint.pdf`).

## License

MIT. See [LICENSE](LICENSE).
