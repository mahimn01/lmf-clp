# Frozen Experimental Protocol — LMF-CLP Overhaul v2 (`PREREG_V2_OVERHAUL`)

**Frozen Date:** 2026-12-15 (prior to executing any v2 model inference)
**Models:** `mlx-community/Qwen3.5-4B-4bit` and `mlx-community/Qwen3.5-9B-4bit` (greedy decoding, `temp=0.0`), run in a single process per model across all arms so timing and token ratios are strictly comparable within session.

## 1. Hypotheses and Design Principles

Every experimental comparison isolates **one architectural variable at a time** under matched generation limits, matched BM25 scoring inputs, and symmetric forced-mode prompting:

1. **H1 (Truncation & Ceiling Removal):** Setting a uniform `max_tokens = 210` across all Suite A arms (plain and gated) eliminates mid-reply truncation (`hit_max_tokens` logged on every row).
2. **H2 (Per-Document Retrieval vs. Budget-Matched Tuple Memory):** On both Suite A v2 (realistic ~2.7k-char engineering docs, 1,400-char retrieval budget) and Suite B v2 (MultiHop-RAG tuple QA, 4,800-char retrieval budget), per-document retrieval (`LMF-BM25-NoOverlap`, `LMF-CLP-NoSup`, `LMF-CLP-NoGate`) is compared against budget-matched `Mono-Lattice` dossiers with exact break-even reporting (queries per tuple where `Mono-Lattice` amortizes its ingestion cost).
3. **H3 (Clean 1-Variable Ablation Ladder):**
   - `No-Context`: question-only prior floor (no documents).
   - `Isolated-Full`: full entitled files, no gate.
   - `Isolated-Full+Gate`: full entitled files + deterministic quote/expression verifier.
   - `Mono-Lattice`: intersection-scoped multi-file dossier (`max_tokens=220` Suite A; `max_tokens=900` Suite B to tightly match the 4,800-char retrieval budget).
   - `LMF-Summary`: per-document 80-word abstractive summary.
   - `LMF-BM25`: overlapping 3-segment chunk RAG (`overlap_lines=1`, 0 ingestion tokens).
   - `LMF-BM25-NoOverlap`: non-overlapping 3-segment chunks (`overlap_lines=0`, 0 ingestion tokens, identical header handling) — **isolates overlap budget waste**.
   - `LMF-CLP-NoSup`: AST/YAML/paragraph span ledger **without** supersession LLM pass (0 ingestion tokens, identical BM25 text `[doc_id + text]`, `include_symbol_in_bm25=False`) — **isolates structural span boundaries**.
   - `LMF-CLP-NoGate`: identical span ledger **with** per-prose-doc supersession LLM pass — **isolates supersession indexing alone**.
   - `LMF-CLP`: `LMF-CLP-NoGate` + deterministic quote/expression verifier — **isolates `+Gate` alone**.
4. **H4 (Symmetric Forced-Mode Auditing & Failure Attribution):** In forced mode, **both** plain and gated prompts (including the verifier retry prompt) prohibit outputting `UNANSWERABLE`. Any gated response that still fails verification after retry emits the model's extracted answer tagged `certified_forced = False` (flagged unverified guess). Every gated row logs `attempt1_reason`, `attempt1_detail`, `attempt2_reason`, `attempt2_detail`, `used_retry`, and raw outputs so failure modes (including on free-form MultiHop-RAG news) are measured rather than inferred.

## 2. Workloads

### Suite A v2 — Controlled Multi-File Engineering & Changelog QA
- **Scale:** 5 independent seeds (`101, 102, 103, 104, 105`) × 30 distinct templates per seed = **150 queries** (`120` answerable across **24 distinct answerable templates** + `30` unanswerable across **6 distinct templates**) + 60 unauthorized/cross-team security probes.
- **Files per service (8 services/seed):** ~2,700 chars total across `limits.py` (~22 lines), `policy.yaml` (~15 lines), and `postmortem.md` (~6 paragraphs containing a realistic 3-stage Monday → Tuesday → Thursday operational changelog interleaved with telemetry/capacity/sign-off paragraphs), plus restricted `audit_secret.md`.
- **Matched retrieval budget:** `1,400` chars (~50% of full 3-file context).
- **Zero phrasing-to-label shortcuts:** Every single boolean template across `prose_supersession` (T6), `cross_doc_bool` (T13–T18), and `post_edit_v2` (T24) has independently balanced `Yes`/`No` ground truth across the 5 seeds (2–3 `Yes` and 2–3 `No` per template).
- **Generation cap:** `max_tokens = 210` for all 10 arms (allowed and forced).

### Suite B v2 — External MultiHop-RAG Multi-Document Tuple QA (Tang & Yang, COLM 2024)
- **Scale:** `N = 160` queries (`40 inference`, `40 comparison`, `40 temporal` = `120` answerable + `40 null` unanswerable), `seed = 2026`.
- **Sampling & disclosure:** Qualifying answerable queries have `2 <= k <= 4` evidence articles with each article body `<= 12,000` chars (drawn from >1,300 qualifying queries). To test realistic cross-query sharing without single-article dominance, selection prefers articles already in the shared pool subject to a strict cap of at most **6 queries per article**. Null queries are paired with top-3 BM25 distractor articles from the selected corpus. All arms receive the same $k$ entitled articles per query (tuple-scoped QA); exact Yes/No fraction and `Always-Yes` baseline are reported alongside `No-Context`.
- **Matched retrieval budget:** `4,800` chars; `max_tokens = 64` for plain arms and `320` for gated JSON arms (raised from 210 after smoke testing showed verbatim news quotes truncating mid-JSON at 210 tokens; `hit_max_tokens` logged on every row).

## 3. Primary Metrics & Statistical Inference

- **Accuracy:** Answerable exact/normalized accuracy with 95% percentile bootstrap CIs (`n_boot = 2000`, `seed = 42`), PLUS **per-template win/loss/tie counts and template-clustered paired Wilcoxon / sign tests** over the 24 distinct Suite A templates so correlated template repeats are not treated as independent draws.
- **Stale errors:** Tracked both on the extracted `FINAL:` answer (`stale_final`) and anywhere in the raw generation (`stale_anywhere`) against all superseded values (Monday and Tuesday).
- **Verification / Selective Auditing:** Unlabelled errors in allowed and forced modes, flagged guesses in forced mode, and exact distribution of `gate_reason` codes.
- **Multiple comparisons:** Two-sided exact McNemar tests (per-query) AND template-clustered paired tests on pre-specified focal contrasts (`LMF-CLP-NoGate` vs `LMF-CLP-NoSup`, `LMF-CLP-NoSup` vs `LMF-BM25-NoOverlap`, `LMF-BM25-NoOverlap` vs `LMF-BM25`, `LMF-CLP-NoGate` vs `Mono-Lattice`, `LMF-CLP-NoGate` vs `Isolated-Full`, `LMF-CLP` vs `LMF-CLP-NoGate` forced unmarked errors, `Isolated-Full+Gate` vs `Isolated-Full` forced unmarked errors), Holm-Bonferroni corrected within each suite × model.
- **Cost & Break-Even:** Exact ingestion tokens, query tokens, total tokens, wall-clock time within the same process, and `Mono-Lattice` amortization break-even queries per tuple.
