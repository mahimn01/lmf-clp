# Pre-Registration Amendment 1 (Post-Freeze Harness Defect Fix)

Recorded on 2026-12-06 immediately after inspecting `exp2_stageb_results.json` (`prereg_sha256: a7d95637c46e7e420d4ecb0b4b134a7ee011a8d270d2f7bb4acc27ed7f8276e8`).

## 1. Observed Defect in `exp2_stageb_results.json`

In the initial frozen run:
- `LMF-CLP-NoGate` achieved `95.0%` answerable accuracy on `Qwen3.5-4B-4bit` (`+27.5 pp` over `Isolated-Full`) and `97.5%` on `Qwen3.5-9B-4bit` (`+3.3 pp` over `Isolated-Full`) at `0.686x--0.687x` token cost.
- However, `LMF-CLP` scored `0.0%` answerable accuracy on `Qwen3.5-4B-4bit` and `40.83%` on `Qwen3.5-9B-4bit`, while consuming `923.7s` and `1520.2s` (`2.5x` the tokens of `LMF-CLP-NoGate`).

Inspection of the harness code revealed two deterministic interface bugs between `CLP_SYNTH_SYS_*` (`exp2_stageb_mlx.py`) and `verify_compositional_answer` (`src/lmf_clp/verify.py`):
1. **Bracketed Key Mismatch:** `WorkingWindow` formatted headers as `[payments/limits.py@1:7-7#8f3e2a1b9c]` and the prompt instructed `"span_id": "<exact bracketed span_id>"`, causing `Qwen3.5-4B-4bit` to emit `"[payments/...]"` with surrounding brackets on 100% of calls, whereas `verify.py` looked up unbracketed keys in `span_map`, failing every 4B citation as `unknown_or_unentitled_span`.
2. **Verbose Span-ID Truncation:** Echoing 40+ character path-and-hash identifiers across 2--3 citations caused multi-citation JSON responses to hit the 210-token cap mid-object and trigger redundant repair passes.

## 2. Amendment Scope

- Introduce short local window aliases `@1, @2, ..., @k` in `WorkingWindow` mapped deterministically 1-to-1 to `(span_id, text_sha256)` (matching `context-ledger` v4's `@k` span references), and strip optional `[]` brackets in `verify_compositional_answer`.
- In Stage 2 out-of-fold calibration, guard degenerate zero-error training folds (`len(np.unique(y_tr)) < 2`, triggered when `Qwen3.5-9B-4bit` reaches `100%` accuracy on training subsystems) with Laplace's Beta(1,1) posterior mean `(k + 1) / (n + 2)` rather than crashing `LogisticRegression.fit`.
- Keep the corpus generator, `seed=20261206`, all 140 queries, all 20 security/revocation probes, all baseline arms, model checkpoints, and grading rules unchanged.
- Retain `experiments/results/exp2_stageb_results.json` unmodified as the archived v1 record, and write the amended evaluation to `experiments/results/exp2_stageb_amended.json`. Both the defect and the amendment are disclosed in the paper.
