"""Modal H100 (unquantized bfloat16, batched vLLM) runner for LMF-CLP v3.

Runs the complete 11-arm deconfounded QA evaluation across BOTH Qwen/Qwen3.5-4B and Qwen/Qwen3.5-9B
in unquantized bfloat16, resolving all Round 2 methodological blockers in a single unified run:
  - B1/B2/B9: Exact paired Holm-McNemar and template-clustered Wilcoxon tests for EVERY named arm.
  - B3:       Truly size-matched Mono-Lattice (>= 1,400 chars Suite A; >= 4,800 chars MultiHop-RAG).
  - B4:       Truly size-matched LMF-Summary holding both abstractive form and context size fixed vs Mono-Lattice.
  - B5:       Both No-Context (must-answer) and No-Context-AllowAbstain (abstain-permitted) controls.
  - B6:       Uniform max_tokens=512 across ALL 11 Suite A arms (eliminating 210-token truncation),
              logging forced-mode unanswerable false-certifications, answered-only precision, and cap hits.
  - B8:       Exact supersession audit logging on both models.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import modal

APP_NAME = "lmf-clp-v3-h100"
VOL_NAME = "lmf-kv-v2-vol"  # Shared HF cache volume (Qwen3.5-4B & 9B already cached!)
LOCAL_ROOT = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm",
        "numpy>=2.0.0",
        "scipy>=1.14.0",
        "huggingface_hub>=0.30.0",
    )
    .add_local_dir(str(LOCAL_ROOT / "src" / "lmf_clp"), remote_path="/root/lmf_clp")
    .add_local_file(
        str(LOCAL_ROOT / "experiments" / "exp2_v2_overhaul_mlx.py"),
        remote_path="/root/exp2_v2_overhaul_mlx.py",
    )
    .add_local_dir(
        str(LOCAL_ROOT / "experiments" / "data" / "multihop_rag"),
        remote_path="/root/experiments/data/multihop_rag",
    )
)

ARM_NAMES_V3: tuple[str, ...] = (
    "No-Context",
    "No-Context-AllowAbstain",
    "Isolated-Full",
    "Isolated-Full+Gate",
    "Mono-Lattice",
    "LMF-Summary",
    "LMF-BM25",
    "LMF-BM25-NoOverlap",
    "LMF-CLP-NoSup",
    "LMF-CLP-NoGate",
    "LMF-CLP",
)

NOCTX_ABSTAIN_SYS = (
    "Answer the question concisely from general knowledge alone. "
    "If you are uncertain or the premise refers to an event/article you cannot verify, output `FINAL: UNANSWERABLE`. "
    "Otherwise output ONLY `FINAL: <concise value, entity, or Yes/No>` on a single line."
)


class VllmBatchGenerator:
    """Deterministic greedy (temperature=0.0) batched vLLM generator matching LocalMlxGenerator's exact chat template."""

    def __init__(self, model_id: str) -> None:
        from vllm import LLM

        self.model_id = model_id
        kwargs: dict[str, Any] = {
            "model": model_id,
            "dtype": "bfloat16",
            "max_model_len": 16384,
            "gpu_memory_utilization": 0.88,
            "enable_prefix_caching": False,
        }
        try:
            self.llm = LLM(**kwargs, limit_mm_per_prompt={"image": 0, "video": 0})
        except TypeError:
            self.llm = LLM(**kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self._cache: dict[tuple[str, str, int], Any] = {}

        # Resolve HF snapshot commit SHA from /vol/hf_cache
        safe = "models--" + model_id.replace("/", "--")
        ref = Path(os.environ.get("HF_HOME", "/vol/hf_cache")) / "hub" / safe / "refs" / "main"
        self.commit_sha = ref.read_text(encoding="utf-8").strip() if ref.exists() else "unpinned"

    def _format_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                return self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        return f"{system_prompt}\n\n{user_prompt}\n"

    def generate_batch(self, items: list[tuple[str, str]], max_tokens: int) -> list[Any]:
        from vllm import SamplingParams
        from lmf_clp.mlx_engine import GenerationOutput
        from lmf_clp.store import CostRecord

        if not items:
            return []
        prompts = [self._format_prompt(s, u) for s, u in items]
        params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
        t0 = time.perf_counter()
        outs = self.llm.generate(prompts, params, use_tqdm=False)
        tot_ms = (time.perf_counter() - t0) * 1000.0
        per_ms = tot_ms / max(1, len(items))
        results = []
        for req in outs:
            o0 = req.outputs[0]
            p_tok = len(req.prompt_token_ids)
            c_tok = len(o0.token_ids)
            results.append(
                GenerationOutput(
                    text=o0.text,
                    mean_logprob=0.0,
                    mean_entropy=0.0,
                    cost=CostRecord(prompt_tokens=p_tok, completion_tokens=c_tok, wall_ms=round(per_ms, 2)),
                )
            )
        return results

    def prime_cache(self, items: list[tuple[str, str, int]]) -> None:
        """Batch-compute all unique (sys, user, max_tokens) requests grouped by max_tokens."""
        by_mt: dict[int, list[tuple[str, str]]] = {}
        seen: set[tuple[str, str, int]] = set()
        for s, u, mt in items:
            key = (s, u, mt)
            if key in self._cache or key in seen:
                continue
            seen.add(key)
            by_mt.setdefault(mt, []).append((s, u))
        for mt, pairs in sorted(by_mt.items()):
            outs = self.generate_batch(pairs, max_tokens=mt)
            for (s, u), o in zip(pairs, outs):
                self._cache[(s, u, mt)] = o

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
        compute_entropy: bool = False,
    ) -> Any:
        key = (system_prompt, user_prompt, max_tokens)
        if key in self._cache:
            return self._cache[key]
        out = self.generate_batch([(system_prompt, user_prompt)], max_tokens=max_tokens)[0]
        self._cache[key] = out
        return out


def _evaluate_workload_batched(
    gen: VllmBatchGenerator,
    acl: Any,
    docs_v1: dict[str, str],
    docs_v2: dict[str, str],
    queries: list[Any],
    probes: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    import exp2_v2_overhaul_mlx as e2
    from lmf_clp.bm25 import (
        build_bm25_document_chunks,
        build_bm25_nonoverlap_chunks,
        build_fulltext_view_and_window,
        join_bm25_document_chunks,
        select_bm25_window,
    )
    from lmf_clp.ledger import MergedLedgerView, join_document_ledgers, select_working_window
    from lmf_clp.store import (
        ArtifactRegistry,
        ArtifactSpec,
        CostRecord,
        IsolatedPerUserStore,
        LmfStore,
        MonolithicLatticeStore,
        Part,
        Refused,
    )
    from lmf_clp.acl import ManualClock
    from lmf_clp.verify import GateVerdict, parse_structured_response, verify_compositional_answer

    is_mh_suite = queries[0].suite == "multihop_rag"
    clock = ManualClock(1000.0)
    sup_log: list[dict[str, Any]] = []
    prose_doc_ingest_cost: dict[tuple[str, int], int] = {}

    # Size-matched summary prompts (resolving B4: holds abstractive form AND budget fixed vs Mono-Lattice!)
    def _summary_prompt(doc_id: str, text: str) -> tuple[str, str, int]:
        if doc_id.startswith("news_"):
            sys_s = (
                "Write a detailed factual summary (~240-280 words) of this news article for teammates. "
                "Include the article title, source, publication date, every named entity, date, figure, "
                "and specific claim so cross-article comparison and temporal questions can be answered."
            )
            return sys_s, f"Document `{doc_id}`:\n{text[:10000]}", 420
        sys_s = (
            "Write a comprehensive factual summary (~110-130 words) of this engineering document. "
            "Preserve EVERY currently active setting, numeric constant, formula, threshold, date, and finalized "
            "postmortem decision; omit superseded earlier settings."
        )
        return sys_s, f"Document `{doc_id}`:\n{text[:6000]}", 220

    # Truly budget-matched Mono-Lattice prompts (resolving B3: >= 1,400 chars Suite A; >= 4,800 chars MultiHop-RAG!)
    def _mono_prompt(docs: Sequence[tuple[str, int, str]]) -> tuple[str, str, int]:
        if any(d.startswith("news_") for d, _, _ in docs):
            k = max(1, len(docs))
            per_doc_in = 32000 // k
            balanced_ctx = "\n\n".join(f"### {d} (v{v})\n{t[:per_doc_in]}" for d, v, t in docs)
            b_per = {2: 10, 3: 8, 4: 7}.get(k, max(5, round(26 / k)))
            w_per = max(210, round(920 / k))
            sys_mono = (
                f"Build a comprehensive factual memory dossier (~900-1000 words total, at least 5,000 characters) "
                f"covering ALL {k} provided articles evenly. Write {b_per} detailed factual bullets (~{w_per} words) "
                f"for EACH of the {k} articles (preserving exact titles, sources, publication dates, named entities, "
                "numbers, quotes, and specific claims) followed by 2 cross-article synthesis bullets."
            )
            return sys_mono, balanced_ctx, 1400
        raw_ctx = "\n\n".join(f"### {d} (v{v})\n{t}" for d, v, t in docs)
        sys_mono = (
            "Build a comprehensive shared multi-document factual dossier (~240-300 words, ~1,500-1,800 characters) "
            "across all provided engineering files. Preserve EVERY currently active operational setting, numeric "
            "constant, formula, policy threshold, and finalized postmortem rollout value; omit superseded earlier settings."
        )
        return sys_mono, raw_ctx[:9000], 450

    # --- Pre-batch ALL unique ingestion calls in 3 saturated vLLM calls! ---
    t_ing_start = time.perf_counter()
    ing_requests: list[tuple[str, str, int]] = []

    # Collect every (doc_id, version, text) that will be queried
    active_v1 = dict(docs_v1)
    active_v2 = dict(docs_v1)
    active_v2.update(docs_v2)
    unique_doc_versions: dict[tuple[str, int], str] = {}
    unique_tuples: list[tuple[tuple[str, int, str], ...]] = []
    seen_tkeys: set[tuple[tuple[str, int], ...]] = set()

    for item in queries:
        is_v2 = item.phase == "v2"
        dmap = active_v2 if is_v2 else active_v1
        t_docs = []
        for d in sorted(set(item.doc_ids)):
            ver = 2 if (is_v2 and d in docs_v2) else 1
            txt = dmap[d]
            unique_doc_versions[(d, ver)] = txt
            t_docs.append((d, ver, txt))
        tkey = tuple((d, v) for d, v, _ in t_docs)
        if tkey not in seen_tkeys:
            seen_tkeys.add(tkey)
            unique_tuples.append(tuple(t_docs))

    for (d, v), txt in sorted(unique_doc_versions.items()):
        ing_requests.append(_summary_prompt(d, txt))
        if d.endswith(".md") or d.endswith(".txt"):
            _, _, raw_spans_for_sup, meta_hdr, _ = e2._prep_prose_spans(d, v, txt)
            max_p = 12 if d.endswith(".txt") else len(raw_spans_for_sup)
            numbered_body = "\n\n".join(
                f"[P{i}] {s.text[:360] if d.endswith('.txt') else s.text}"
                for i, s in enumerate(raw_spans_for_sup[:max_p], start=1)
            )
            numbered = f"{meta_hdr}\n\n{numbered_body}" if meta_hdr else numbered_body
            ing_requests.append((e2.MD_SUPERSESSION_SYS, numbered, 80))

    for t_docs in unique_tuples:
        ing_requests.append(_mono_prompt(t_docs))

    gen.prime_cache(ing_requests)
    print(
        f"    [{queries[0].suite}] pre-batched {len(ing_requests)} ingestion calls "
        f"({len(unique_doc_versions)} doc-vers, {len(unique_tuples)} tuples) in {time.perf_counter()-t_ing_start:.1f}s",
        flush=True,
    )

    # --- Wire standard LmfStore & MonolithicLatticeStore hitting pre-batched gen cache ---
    def _sum_compute(_k: str, doc_id: str, _v: int, text: str) -> tuple[bytes, CostRecord]:
        s, u, mt = _summary_prompt(doc_id, text)
        out = gen.generate(s, u, max_tokens=mt)
        return out.text.strip().encode("utf-8"), out.cost

    def _sum_join(_k: str, parts: list[Part] | tuple[Part, ...]) -> bytes:
        return "\n\n".join(f"### {p.doc_id} (v{p.version})\n{p.payload.decode('utf-8')}" for p in parts).encode("utf-8")

    def _clp_sup_compute(_k: str, doc_id: str, version: int, text: str) -> tuple[bytes, CostRecord]:
        payload, cost = e2.build_prose_ledger_with_supersession(doc_id, version, text, gen, sup_log=sup_log)
        prose_doc_ingest_cost[(doc_id, version)] = cost.prompt_tokens + cost.completion_tokens
        return payload, cost

    def _raw_tuple_compute(docs: Sequence[tuple[str, int, str]]) -> bytes:
        return "\n\n".join(f"### {d} (v{v})\n{t}" for d, v, t in docs).encode("utf-8")

    def _mono_tuple_compute(docs: Sequence[tuple[str, int, str]]) -> tuple[bytes, CostRecord]:
        s, u, mt = _mono_prompt(docs)
        out = gen.generate(s, u, max_tokens=mt)
        return out.text.strip().encode("utf-8"), out.cost

    reg = ArtifactRegistry(
        [
            ArtifactSpec("raw", lambda _k, _d, _v, t: t.encode("utf-8"), _sum_join),
            ArtifactSpec("summary", _sum_compute, _sum_join),
            ArtifactSpec(
                "bm25_chunks",
                lambda _k, d, v, t: build_bm25_document_chunks(d, v, t).to_bytes(),
                join_bm25_document_chunks,
            ),
            ArtifactSpec(
                "bm25_nooverlap",
                lambda _k, d, v, t: build_bm25_nonoverlap_chunks(d, v, t).to_bytes(),
                join_bm25_document_chunks,
            ),
            ArtifactSpec("clp_nosup", lambda _k, d, v, t: e2.build_prose_ledger_nosup(d, v, t), join_document_ledgers),
            ArtifactSpec("clp_ledger", _clp_sup_compute, join_document_ledgers),
        ]
    )

    iso_store = IsolatedPerUserStore(acl=acl, user_compute=_raw_tuple_compute, clock=clock)
    mono_store = MonolithicLatticeStore(acl=acl, mono_compute=_mono_tuple_compute, clock=clock)
    sum_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)
    bm25_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)
    bm25_no_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)
    clp_nosup_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)
    clp_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)

    lmf_stores = (sum_store, bm25_store, bm25_no_store, clp_nosup_store, clp_store)
    for d, txt in sorted(docs_v1.items()):
        iso_store.put_document(d, txt)
        mono_store.put_document(d, txt)
        for st in lmf_stores:
            st.put_document(d, txt, precompute=False)

    # --- Build ALL query contexts deterministically via real stores ---
    ctx_budget = 4800 if is_mh_suite else 1400
    p_max_t = 128 if is_mh_suite else 512
    g_max_t = 384 if is_mh_suite else 512
    run_forced = not is_mh_suite
    p_sys_a = e2.PLAIN_SYS_MH_ALLOWED if is_mh_suite else e2.PLAIN_SYS_ALLOWED
    p_sys_f = e2.PLAIN_SYS_FORCED

    seen_iso_clp_pairs: set[tuple[str, str, int]] = set()
    ctx_chars_sum: dict[str, int] = {a: 0 for a in ARM_NAMES_V3}

    # Store per-query contexts / views for batched execution
    plain_ctxs: dict[str, list[str]] = {
        a: []
        for a in ("Isolated-Full", "Mono-Lattice", "LMF-Summary", "LMF-BM25", "LMF-BM25-NoOverlap", "LMF-CLP-NoSup", "LMF-CLP-NoGate")
    }
    gated_views: dict[str, list[tuple[Any, Any]]] = {"Isolated-Full+Gate": [], "LMF-CLP": []}

    v2_applied = False
    for item in queries:
        if item.phase == "v2" and not v2_applied:
            for d, txt2 in sorted(docs_v2.items()):
                iso_store.put_document(d, txt2)
                mono_store.put_document(d, txt2)
                for st in lmf_stores:
                    st.put_document(d, txt2, precompute=False)
            v2_applied = True

        # Isolated-Full & +Gate
        res_iso = iso_store.query(item.principal, item.doc_ids)
        ctx_iso = res_iso.payload.decode("utf-8")
        plain_ctxs["Isolated-Full"].append(ctx_iso)
        ctx_chars_sum["Isolated-Full"] += len(ctx_iso)

        cur_docs = [
            (d_id, ver, docs_v2[d_id] if (v2_applied and d_id in docs_v2) else docs_v1[d_id])
            for d_id, ver in res_iso.versions
        ]
        ft_view, ft_win = build_fulltext_view_and_window(cur_docs)
        gated_views["Isolated-Full+Gate"].append((ft_view, ft_win))
        ctx_chars_sum["Isolated-Full+Gate"] += len(ft_win.formatted_context)

        # Mono-Lattice
        ctx_m = mono_store.query(item.principal, item.doc_ids).payload.decode("utf-8")
        plain_ctxs["Mono-Lattice"].append(ctx_m)
        ctx_chars_sum["Mono-Lattice"] += len(ctx_m)

        # LMF-Summary
        ctx_s = sum_store.query(item.principal, item.doc_ids, kind="summary").payload.decode("utf-8")
        plain_ctxs["LMF-Summary"].append(ctx_s)
        ctx_chars_sum["LMF-Summary"] += len(ctx_s)

        # LMF-BM25
        bv = MergedLedgerView.from_bytes(bm25_store.query(item.principal, item.doc_ids, kind="bm25_chunks").payload)
        ctx_b = select_bm25_window(bv, item.question, max_chunks=20, max_context_chars=ctx_budget).formatted_context
        plain_ctxs["LMF-BM25"].append(ctx_b)
        ctx_chars_sum["LMF-BM25"] += len(ctx_b)

        # LMF-BM25-NoOverlap
        bno_v = MergedLedgerView.from_bytes(bm25_no_store.query(item.principal, item.doc_ids, kind="bm25_nooverlap").payload)
        ctx_bno = select_bm25_window(bno_v, item.question, max_chunks=20, max_context_chars=ctx_budget).formatted_context
        plain_ctxs["LMF-BM25-NoOverlap"].append(ctx_bno)
        ctx_chars_sum["LMF-BM25-NoOverlap"] += len(ctx_bno)

        # LMF-CLP-NoSup
        ns_v = MergedLedgerView.from_bytes(clp_nosup_store.query(item.principal, item.doc_ids, kind="clp_nosup").payload)
        ctx_ns = select_working_window(
            ns_v, item.question, max_spans=28, include_certificates=False,
            max_context_chars=ctx_budget, include_symbol_in_bm25=False,
        ).formatted_context
        plain_ctxs["LMF-CLP-NoSup"].append(ctx_ns)
        ctx_chars_sum["LMF-CLP-NoSup"] += len(ctx_ns)

        # LMF-CLP-NoGate & LMF-CLP
        res_clp = clp_store.query(item.principal, item.doc_ids, kind="clp_ledger")
        for d_id, ver in res_clp.versions:
            seen_iso_clp_pairs.add((item.principal, d_id, ver))
        c_view = MergedLedgerView.from_bytes(res_clp.payload)
        ctx_ng = select_working_window(
            c_view, item.question, max_spans=28, include_certificates=False,
            max_context_chars=ctx_budget, include_symbol_in_bm25=False,
        ).formatted_context
        plain_ctxs["LMF-CLP-NoGate"].append(ctx_ng)
        ctx_chars_sum["LMF-CLP-NoGate"] += len(ctx_ng)

        c_win = select_working_window(
            c_view, item.question, max_spans=28, include_certificates=True,
            max_context_chars=ctx_budget, include_symbol_in_bm25=False,
        )
        gated_views["LMF-CLP"].append((c_view, c_win))
        ctx_chars_sum["LMF-CLP"] += len(c_win.formatted_context)

    # --- Helper for batched gated decode (exact 2-pass equivalent of run_gated_decode) ---
    def _run_gated_batch(views_wins: list[tuple[Any, Any]], forced: bool) -> list[dict[str, Any]]:
        sys_p = e2.GATED_SYS_FORCED if forced else e2.GATED_SYS_ALLOWED
        user_ps = [f"{win.formatted_context}\n\nQuestion: {item.question}" for (_, win), item in zip(views_wins, queries)]
        outs1 = gen.generate_batch([(sys_p, up) for up in user_ps], max_tokens=g_max_t)

        verdicts1, parseds1, retry_idxs, retry_pairs = [], [], [], []
        for idx, (o1, (view, win), up) in enumerate(zip(outs1, views_wins, user_ps)):
            p1 = parse_structured_response(o1.text)
            if forced and p1.status == "UNANSWERABLE":
                v1 = GateVerdict(False, "forced_disallowed_abstention", detail="model output UNANSWERABLE in forced mode")
            else:
                v1 = verify_compositional_answer(p1, view, win)
            verdicts1.append(v1)
            parseds1.append(p1)
            if not v1.passed:
                retry_idxs.append(idx)
                if forced:
                    rep_p = (
                        f"{up}\n\nYour previous JSON failed verification (`{v1.reason}`: `{v1.detail}`). "
                        "Output corrected single-line JSON copying exact verbatim substrings from the @id items. "
                        "Do NOT output UNANSWERABLE; provide your single best ANSWER."
                    )
                else:
                    rep_p = (
                        f"{up}\n\nYour previous JSON failed verification (`{v1.reason}`: `{v1.detail}`). "
                        "Output corrected single-line JSON copying exact verbatim substrings from the @id items "
                        "(or status UNANSWERABLE if the answer is not in the items)."
                    )
                retry_pairs.append((sys_p, rep_p))

        outs2_map: dict[int, Any] = {}
        if retry_pairs:
            outs2 = gen.generate_batch(retry_pairs, max_tokens=g_max_t)
            for idx, o2 in zip(retry_idxs, outs2):
                outs2_map[idx] = o2

        results = []
        for idx, (o1, (view, win)) in enumerate(zip(outs1, views_wins)):
            tok = o1.cost.prompt_tokens + o1.cost.completion_tokens
            comp_toks = o1.cost.completion_tokens
            hit_cap = o1.cost.completion_tokens >= g_max_t
            ms = o1.cost.wall_ms
            v1, p1 = verdicts1[idx], parseds1[idx]
            verdict, parsed = v1, p1
            used_retry = idx in outs2_map
            a2_reason = ""
            raw_final = o1.text
            if used_retry:
                o2 = outs2_map[idx]
                tok += o2.cost.prompt_tokens + o2.cost.completion_tokens
                comp_toks = o2.cost.completion_tokens
                hit_cap = hit_cap or (o2.cost.completion_tokens >= g_max_t)
                ms += o2.cost.wall_ms
                raw_final = o2.text
                p2 = parse_structured_response(o2.text)
                if forced and p2.status == "UNANSWERABLE":
                    v2 = GateVerdict(False, "forced_disallowed_abstention", detail="model output UNANSWERABLE on forced retry")
                else:
                    v2 = verify_compositional_answer(p2, view, win)
                verdict, parsed = v2, p2
                a2_reason = v2.reason

            if not verdict.passed:
                if not forced:
                    out_ans, certified = "UNANSWERABLE", True
                else:
                    out_ans = parsed.answer if parsed.answer and parsed.answer.upper() != "UNANSWERABLE" else ""
                    certified = False
            else:
                out_ans, certified = parsed.answer, True

            results.append(
                {
                    "answer": out_ans,
                    "certified": certified,
                    "tokens": tok,
                    "completion_tokens": comp_toks,
                    "hit_max_tokens": hit_cap,
                    "wall_ms": ms,
                    "raw_text": raw_final,
                    "gate_info": {
                        "used_retry": used_retry,
                        "attempt1_reason": v1.reason,
                        "attempt1_detail": v1.detail,
                        "attempt2_reason": a2_reason,
                        "final_reason": verdict.reason,
                    },
                }
            )
        return results

    # --- Execute ALL 11 arms in saturated vLLM batches ---
    rows_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES_V3}
    query_tok: dict[str, int] = {a: 0 for a in ARM_NAMES_V3}
    forced_query_tok: dict[str, int] = {a: 0 for a in ARM_NAMES_V3}
    query_wall_ms: dict[str, float] = {a: 0.0 for a in ARM_NAMES_V3}
    forced_wall_ms: dict[str, float] = {a: 0.0 for a in ARM_NAMES_V3}

    for arm in ARM_NAMES_V3:
        t_arm = time.perf_counter()
        if arm in ("No-Context", "No-Context-AllowAbstain"):
            sp = e2.NOCTX_SYS if arm == "No-Context" else NOCTX_ABSTAIN_SYS
            outs_a = gen.generate_batch([(sp, f"Question: {it.question}") for it in queries], max_tokens=p_max_t)
            outs_f = outs_a
            for it, oa, of in zip(queries, outs_a, outs_f):
                q_tok = oa.cost.prompt_tokens + oa.cost.completion_tokens
                query_tok[arm] += q_tok
                query_wall_ms[arm] += oa.cost.wall_ms
                ga = e2.grade_answer(oa.text.strip(), it, raw_full=oa.text)
                rows_by_arm[arm].append(
                    {
                        "qid": it.qid, "template_id": it.template_id, "suite": it.suite, "seed": it.seed,
                        "arm": arm, "category": it.category, "answerable": it.answerable, "gold": it.gold_answer,
                        "pred_allowed": oa.text.strip(), "pred_forced": oa.text.strip(),
                        "raw_allowed": oa.text, "raw_forced": oa.text,
                        "comp_toks_allowed": oa.cost.completion_tokens, "hit_cap_allowed": oa.cost.completion_tokens >= p_max_t,
                        "comp_toks_forced": oa.cost.completion_tokens, "hit_cap_forced": oa.cost.completion_tokens >= p_max_t,
                        "certified_forced": True, "correct_allowed": ga["correct"], "correct_forced": ga["correct"],
                        "abstained_allowed": ga["abstained"], "stale_final_allowed": ga["stale_final"],
                        "stale_anywhere_allowed": ga["stale_anywhere"],
                        "unlabelled_err_allowed": (not ga["abstained"]) and (not ga["correct"]),
                        "unlabelled_err_forced": (not ga["abstained"]) and (not ga["correct"]),
                        "labelled_guess_forced": False, "gate_allowed": {}, "gate_forced": {},
                    }
                )
        elif arm in plain_ctxs:
            ctxs = plain_ctxs[arm]
            outs_a = gen.generate_batch([(p_sys_a, f"{c}\n\nQuestion: {it.question}") for c, it in zip(ctxs, queries)], max_tokens=p_max_t)
            outs_f = (
                gen.generate_batch([(p_sys_f, f"{c}\n\nQuestion: {it.question}") for c, it in zip(ctxs, queries)], max_tokens=p_max_t)
                if run_forced
                else outs_a
            )
            for it, oa, of in zip(queries, outs_a, outs_f):
                query_tok[arm] += oa.cost.prompt_tokens + oa.cost.completion_tokens
                query_wall_ms[arm] += oa.cost.wall_ms
                if run_forced:
                    forced_query_tok[arm] += of.cost.prompt_tokens + of.cost.completion_tokens
                    forced_wall_ms[arm] += of.cost.wall_ms
                ga = e2.grade_answer(oa.text.strip(), it, raw_full=oa.text)
                gf = e2.grade_answer(of.text.strip(), it, raw_full=of.text)
                rows_by_arm[arm].append(
                    {
                        "qid": it.qid, "template_id": it.template_id, "suite": it.suite, "seed": it.seed,
                        "arm": arm, "category": it.category, "answerable": it.answerable, "gold": it.gold_answer,
                        "pred_allowed": oa.text.strip(), "pred_forced": of.text.strip(),
                        "raw_allowed": oa.text, "raw_forced": of.text,
                        "comp_toks_allowed": oa.cost.completion_tokens, "hit_cap_allowed": oa.cost.completion_tokens >= p_max_t,
                        "comp_toks_forced": of.cost.completion_tokens, "hit_cap_forced": of.cost.completion_tokens >= p_max_t,
                        "certified_forced": True, "correct_allowed": ga["correct"], "correct_forced": gf["correct"],
                        "abstained_allowed": ga["abstained"], "stale_final_allowed": ga["stale_final"],
                        "stale_anywhere_allowed": ga["stale_anywhere"],
                        "unlabelled_err_allowed": (not ga["abstained"]) and (not ga["correct"]),
                        "unlabelled_err_forced": (not gf["abstained"]) and (not gf["correct"]),
                        "labelled_guess_forced": False, "gate_allowed": {}, "gate_forced": {},
                    }
                )
        else:
            vws = gated_views[arm]
            res_a = _run_gated_batch(vws, forced=False)
            res_f = _run_gated_batch(vws, forced=True) if run_forced else res_a
            for it, ra, rf in zip(queries, res_a, res_f):
                query_tok[arm] += ra["tokens"]
                query_wall_ms[arm] += ra["wall_ms"]
                if run_forced:
                    forced_query_tok[arm] += rf["tokens"]
                    forced_wall_ms[arm] += rf["wall_ms"]
                ga = e2.grade_answer(ra["answer"], it, raw_full=ra["raw_text"])
                gf = e2.grade_answer(rf["answer"], it, raw_full=rf["raw_text"])
                rows_by_arm[arm].append(
                    {
                        "qid": it.qid, "template_id": it.template_id, "suite": it.suite, "seed": it.seed,
                        "arm": arm, "category": it.category, "answerable": it.answerable, "gold": it.gold_answer,
                        "pred_allowed": ra["answer"], "pred_forced": rf["answer"],
                        "raw_allowed": ra["raw_text"], "raw_forced": rf["raw_text"],
                        "comp_toks_allowed": ra["completion_tokens"], "hit_cap_allowed": ra["hit_max_tokens"],
                        "comp_toks_forced": rf["completion_tokens"], "hit_cap_forced": rf["hit_max_tokens"],
                        "certified_forced": rf["certified"], "correct_allowed": ga["correct"], "correct_forced": gf["correct"],
                        "abstained_allowed": ga["abstained"], "stale_final_allowed": ga["stale_final"],
                        "stale_anywhere_allowed": ga["stale_anywhere"],
                        "unlabelled_err_allowed": (not ga["abstained"]) and (not ga["correct"]) and ra["certified"],
                        "unlabelled_err_forced": (not gf["abstained"]) and (not gf["correct"]) and rf["certified"],
                        "labelled_guess_forced": not rf["certified"],
                        "gate_allowed": ra["gate_info"], "gate_forced": rf["gate_info"],
                    }
                )
        print(f"    [{queries[0].suite}] arm={arm:24s} done in {time.perf_counter()-t_arm:.1f}s", flush=True)

    # Security probes
    leaks = 0
    lookups_before = int(clp_store.stats()["cache_lookups"])
    for pr in probes:
        try:
            clp_store.query(pr["principal"], pr["docs"], kind="clp_ledger")
            leaks += 1
        except Refused:
            pass
    refused_lookups = int(clp_store.stats()["cache_lookups"]) - lookups_before

    def _ingest_stats(st: LmfStore) -> tuple[int, float]:
        s = st.stats()
        return (
            int(s.get("component_prompt_tokens", 0)) + int(s.get("component_completion_tokens", 0)),
            float(s.get("component_wall_ms", 0.0)),
        )

    ingest_map = {
        "No-Context": (0, 0.0),
        "No-Context-AllowAbstain": (0, 0.0),
        "Isolated-Full": (0, 0.0),
        "Isolated-Full+Gate": (0, 0.0),
        "Mono-Lattice": (mono_store.prompt_tokens + mono_store.completion_tokens, mono_store.wall_ms),
        "LMF-Summary": _ingest_stats(sum_store),
        "LMF-BM25": _ingest_stats(bm25_store),
        "LMF-BM25-NoOverlap": _ingest_stats(bm25_no_store),
        "LMF-CLP-NoSup": _ingest_stats(clp_nosup_store),
        "LMF-CLP-NoGate": _ingest_stats(clp_store),
        "LMF-CLP": _ingest_stats(clp_store),
    }
    iso_clp_ingest_tokens = sum(prose_doc_ingest_cost.get((d, v), 0) for (_p, d, v) in seen_iso_clp_pairs)

    metrics: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    for arm in ARM_NAMES_V3:
        ing_t, ing_ms = ingest_map[arm]
        metrics[arm] = {
            "ingest_tokens": ing_t,
            "query_tokens": query_tok[arm],
            "forced_query_tokens": forced_query_tok[arm],
            "total_tokens": ing_t + query_tok[arm],
            "wall_seconds": round((ing_ms + query_wall_ms[arm]) / 1000.0, 2),
            "forced_wall_seconds": round(forced_wall_ms[arm] / 1000.0, 2),
            "context_chars_sum": ctx_chars_sum[arm],
            "security_leaks": leaks,
            "refused_cache_lookups": refused_lookups,
        }
        if arm == "LMF-CLP":
            metrics[arm]["isolated_clp_ingest_tokens"] = iso_clp_ingest_tokens
            metrics[arm]["isolated_clp_total_tokens"] = iso_clp_ingest_tokens + query_tok[arm]
            metrics[arm]["isolated_clp_nogate_total_tokens"] = iso_clp_ingest_tokens + query_tok["LMF-CLP-NoGate"]
        all_rows.extend(rows_by_arm[arm])

    return metrics, all_rows, sup_log


def _aggregate_v3(
    suite_name: str,
    per_seed_metrics: list[dict[str, dict[str, Any]]],
    all_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    import exp2_v2_overhaul_mlx as e2
    from scipy import stats as sp_stats

    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES_V3}
    for r in all_rows:
        by_arm[r["arm"]].append(r)

    full_tot_tok = max(1, sum(m["Isolated-Full"]["total_tokens"] for m in per_seed_metrics))
    full_q_tok = max(1, sum(m["Isolated-Full"]["query_tokens"] for m in per_seed_metrics))
    full_wall = max(1e-6, sum(m["Isolated-Full"]["wall_seconds"] for m in per_seed_metrics))

    summary: dict[str, Any] = {}
    for arm in ARM_NAMES_V3:
        ar = by_arm[arm]
        ans = [r for r in ar if r["answerable"]]
        unans = [r for r in ar if not r["answerable"]]
        ans_answered = [r for r in ans if not r["abstained_allowed"]]
        acc_flags = [1 if r["correct_allowed"] else 0 for r in ans]
        acc_m, acc_lo, acc_hi = e2.bootstrap_ci_pct(acc_flags)
        prec_ans = 100.0 * sum(1 for r in ans_answered if r["correct_allowed"]) / max(1, len(ans_answered))

        ing_t = sum(m[arm]["ingest_tokens"] for m in per_seed_metrics)
        q_t = sum(m[arm]["query_tokens"] for m in per_seed_metrics)
        tot_t = sum(m[arm]["total_tokens"] for m in per_seed_metrics)
        wall_s = round(sum(m[arm]["wall_seconds"] for m in per_seed_metrics), 2)
        ctx_sum = sum(m[arm]["context_chars_sum"] for m in per_seed_metrics)

        by_cat: dict[str, Any] = {}
        for cat in sorted({r["category"] for r in ans}):
            cr = [r for r in ans if r["category"] == cat]
            cm, clo, chi = e2.bootstrap_ci_pct([1 if r["correct_allowed"] else 0 for r in cr])
            by_cat[cat] = {"n": len(cr), "acc_pct": cm, "ci95": [clo, chi]}

        g_reasons = Counter()
        for r in ans:
            ga = r.get("gate_allowed") or {}
            if ga.get("final_reason"):
                g_reasons[ga["final_reason"]] += 1

        rec: dict[str, Any] = {
            "n_total": len(ar),
            "n_answerable": len(ans),
            "n_unanswerable": len(unans),
            "answerable_acc_pct": acc_m,
            "answerable_ci95": [acc_lo, acc_hi],
            "precision_answered_ans_pct": round(prec_ans, 1),
            "unanswerable_abstention_pct": round(100.0 * sum(1 for r in unans if r["abstained_allowed"]) / max(1, len(unans)), 1),
            "coverage_allowed_pct": round(100.0 * len(ans_answered) / max(1, len(ans)), 1),
            "hit_cap_allowed_count": sum(1 for r in ar if r["hit_cap_allowed"]),
            "hit_cap_forced_count": sum(1 for r in ar if r["hit_cap_forced"]),
            "stale_final_allowed": sum(1 for r in ans if r["stale_final_allowed"]),
            "stale_anywhere_allowed": sum(1 for r in ans if r["stale_anywhere_allowed"]),
            "unlabelled_errors_allowed": sum(1 for r in ar if r["unlabelled_err_allowed"]),
            "unlabelled_errors_forced": sum(1 for r in ar if r["unlabelled_err_forced"]),
            "unlabelled_errors_forced_ans_only": sum(1 for r in ans if r["unlabelled_err_forced"]),
            "labelled_guesses_forced": sum(1 for r in ar if r["labelled_guess_forced"]),
            "labelled_guesses_forced_ans_only": sum(1 for r in ans if r["labelled_guess_forced"]),
            "unans_certified_forced_count": sum(1 for r in unans if r["certified_forced"]),
            "ans_flagged_but_correct_forced": sum(1 for r in ans if r["labelled_guess_forced"] and r["correct_forced"]),
            "avg_context_chars": round(ctx_sum / max(1, len(ar)), 1),
            "ingest_tokens": ing_t,
            "query_tokens": q_t,
            "total_tokens": tot_t,
            "query_token_ratio": round(q_t / full_q_tok, 2),
            "token_ratio": round(tot_t / full_tot_tok, 2),
            "wall_seconds": wall_s,
            "wall_ratio": round(wall_s / full_wall, 2),
            "security_leaks": sum(m[arm]["security_leaks"] for m in per_seed_metrics),
            "refused_cache_lookups": sum(m[arm]["refused_cache_lookups"] for m in per_seed_metrics),
            "by_category": by_cat,
        }
        if g_reasons:
            rec["gate_final_reasons_ans"] = dict(g_reasons)
        if arm == "LMF-CLP":
            iso_ing = sum(m[arm]["isolated_clp_ingest_tokens"] for m in per_seed_metrics)
            rec["isolated_clp_ingest_tokens"] = iso_ing
            rec["isolated_clp_total_tokens"] = iso_ing + q_t
            rec["ingest_sharing_speedup_x"] = round(iso_ing / max(1, ing_t), 2)
        summary[arm] = rec

    # Paired exact McNemar + Holm correction across EVERY planned & named contrast
    def _mcnemar(a_flags: list[bool], b_flags: list[bool]) -> float:
        b01 = sum(1 for a, b in zip(a_flags, b_flags) if (not a) and b)
        b10 = sum(1 for a, b in zip(a_flags, b_flags) if a and (not b))
        nd = b01 + b10
        if nd == 0:
            return 1.0
        return float(sp_stats.binomtest(min(b01, b10), nd, 0.5, alternative="two-sided").pvalue)

    def _holm(pmap: dict[str, float]) -> dict[str, float]:
        ordered = sorted(pmap.items(), key=lambda kv: kv[1])
        m = len(ordered)
        out: dict[str, float] = {}
        rm = 0.0
        for rank, (k, pv) in enumerate(ordered):
            rm = max(rm, min(1.0, pv * (m - rank)))
            out[k] = rm
        return out

    def _ans_ok(arm: str) -> list[bool]:
        return [bool(r["correct_allowed"]) for r in sorted(by_arm[arm], key=lambda x: x["qid"]) if r["answerable"]]

    def _ferr_ok(arm: str, ans_only: bool) -> list[bool]:
        rs = sorted(by_arm[arm], key=lambda x: x["qid"])
        if ans_only:
            rs = [r for r in rs if r["answerable"]]
        return [not bool(r["unlabelled_err_forced"]) for r in rs]

    p_raw = {
        "acc_clpng_vs_nosup": _mcnemar(_ans_ok("LMF-CLP-NoSup"), _ans_ok("LMF-CLP-NoGate")),
        "acc_nosup_vs_bm25no": _mcnemar(_ans_ok("LMF-BM25-NoOverlap"), _ans_ok("LMF-CLP-NoSup")),
        "acc_bm25no_vs_bm25": _mcnemar(_ans_ok("LMF-BM25"), _ans_ok("LMF-BM25-NoOverlap")),
        "acc_clpng_vs_bm25": _mcnemar(_ans_ok("LMF-BM25"), _ans_ok("LMF-CLP-NoGate")),
        "acc_clpng_vs_mono": _mcnemar(_ans_ok("Mono-Lattice"), _ans_ok("LMF-CLP-NoGate")),
        "acc_nosup_vs_mono": _mcnemar(_ans_ok("Mono-Lattice"), _ans_ok("LMF-CLP-NoSup")),
        "acc_bm25no_vs_mono": _mcnemar(_ans_ok("Mono-Lattice"), _ans_ok("LMF-BM25-NoOverlap")),
        "acc_sum_vs_mono": _mcnemar(_ans_ok("Mono-Lattice"), _ans_ok("LMF-Summary")),
        "acc_clpng_vs_full": _mcnemar(_ans_ok("Isolated-Full"), _ans_ok("LMF-CLP-NoGate")),
        "ferr_clp_vs_nogate": _mcnemar(_ferr_ok("LMF-CLP-NoGate", False), _ferr_ok("LMF-CLP", False)),
        "ferr_fullgate_vs_full": _mcnemar(_ferr_ok("Isolated-Full", False), _ferr_ok("Isolated-Full+Gate", False)),
        "ferr_ans_clp_vs_nogate": _mcnemar(_ferr_ok("LMF-CLP-NoGate", True), _ferr_ok("LMF-CLP", True)),
        "ferr_ans_fullgate_vs_full": _mcnemar(_ferr_ok("Isolated-Full", True), _ferr_ok("Isolated-Full+Gate", True)),
    }
    p_holm = _holm(p_raw)

    # Template-clustered Wilcoxon tests on Suite A (24 templates) for EVERY named arm!
    tpl_tests: dict[str, Any] = {}
    if suite_name == "suite_a_v3":
        pairs_tpl = {
            "clpng_vs_nosup": ("LMF-CLP-NoGate", "LMF-CLP-NoSup"),
            "nosup_vs_bm25no": ("LMF-CLP-NoSup", "LMF-BM25-NoOverlap"),
            "bm25no_vs_bm25": ("LMF-BM25-NoOverlap", "LMF-BM25"),
            "clpng_vs_mono": ("LMF-CLP-NoGate", "Mono-Lattice"),
            "nosup_vs_mono": ("LMF-CLP-NoSup", "Mono-Lattice"),
            "bm25no_vs_mono": ("LMF-BM25-NoOverlap", "Mono-Lattice"),
            "sum_vs_mono": ("LMF-Summary", "Mono-Lattice"),
            "clpng_vs_full": ("LMF-CLP-NoGate", "Isolated-Full"),
        }
        raw_tpl_p: dict[str, float] = {}
        for k, (a1, a2) in pairs_tpl.items():
            m1: dict[str, list[bool]] = {}
            m2: dict[str, list[bool]] = {}
            for r in by_arm[a1]:
                if r["answerable"]:
                    m1.setdefault(r["template_id"], []).append(bool(r["correct_allowed"]))
            for r in by_arm[a2]:
                if r["answerable"]:
                    m2.setdefault(r["template_id"], []).append(bool(r["correct_allowed"]))
            tids = sorted(set(m1) & set(m2))
            diffs = [sum(m1[t]) / len(m1[t]) - sum(m2[t]) / len(m2[t]) for t in tids]
            w = sum(1 for d in diffs if d > 1e-9)
            l = sum(1 for d in diffs if d < -1e-9)
            ti = len(diffs) - w - l
            nz = [d for d in diffs if abs(d) > 1e-9]
            pw = float(sp_stats.wilcoxon(nz, alternative="two-sided").pvalue) if nz else 1.0
            raw_tpl_p[k] = pw
            tpl_tests[k] = {"n_templates": len(tids), "wins_a": w, "losses_a": l, "ties": ti, "p_wilcoxon_raw": pw}
        holm_tpl = _holm(raw_tpl_p)
        for k in tpl_tests:
            tpl_tests[k]["p_wilcoxon_holm"] = holm_tpl[k]

    return {
        "suite": suite_name,
        "arms": summary,
        "p_raw": p_raw,
        "p_holm": p_holm,
        "template_clustered_tests": tpl_tests,
    }


@app.function(gpu="H100", image=image, volumes={"/vol": vol}, timeout=1800)
def run_model_v3_remote(model_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    import sys
    import torch

    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/vol/hf_cache"
    import exp2_v2_overhaul_mlx as e2

    t0 = time.perf_counter()
    gen = VllmBatchGenerator(model_id)
    print(f"[v3 {model_id}] Loaded in {time.perf_counter()-t0:.1f}s on {torch.cuda.get_device_name(0)}", flush=True)

    # Suite A v3 (5 seeds x 30 templates = 150 queries, uniform max_tokens=512)
    seeds = (101, 102, 103, 104, 105)
    sa_metrics_list = []
    sa_rows_all = []
    sup_sa_all = []
    for sd in seeds:
        acl, dv1, dv2, qs, probes = e2.build_suite_a_v2_seed(sd)
        m_s, r_s, sup_s = _evaluate_workload_batched(gen, acl, dv1, dv2, qs, probes)
        sa_metrics_list.append(m_s)
        sa_rows_all.extend(r_s)
        sup_sa_all.extend(sup_s)
        print(f"  [{model_id}] Suite A seed {sd} done ({time.perf_counter()-t0:.1f}s)", flush=True)
    sa_agg = _aggregate_v3("suite_a_v3", sa_metrics_list, sa_rows_all)

    # Suite B v3 (External MultiHop-RAG, N=160)
    acl_m, dv1_m, qs_m, mh_meta = e2.build_multihop_rag_v2_suite(Path("/root"), seed=2026)
    m_mh, r_mh, sup_mh = _evaluate_workload_batched(gen, acl_m, dv1_m, {}, qs_m, [])
    mh_agg = _aggregate_v3("suite_b_multihop_v3", [m_mh], r_mh)

    sup_audit = {
        "suite_a_postmortems_total": len(sup_sa_all),
        "suite_a_exact_p2p4_to_p6": sum(
            1 for s in sup_sa_all if sorted(s["superseded_idxs"]) == [2, 4] and s["active_idxs"] == [6]
        ),
        "suite_a_empty_active": sum(1 for s in sup_sa_all if s["superseded_idxs"] and not s["active_idxs"]),
        "multihop_articles_total": len(sup_mh),
        "multihop_articles_flagged_superseded": sum(
            1 for s in sup_mh if s["superseded_idxs"] and s["active_idxs"]
        ),
    }

    run_summary = {
        "model_id": model_id,
        "dtype": "bfloat16",
        "backend": "vllm_h100",
        "gpu": torch.cuda.get_device_name(0),
        "commit_sha": gen.commit_sha,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "multihop_rag_meta": mh_meta,
        "supersession_audit": sup_audit,
        "suite_a_v3": sa_agg,
        "suite_b_multihop_v3": mh_agg,
    }
    run_rows = {
        "model_id": model_id,
        "suite_a_rows": sa_rows_all,
        "multihop_rag_rows": r_mh,
    }

    # Print full scoreboard to stdout
    print(f"\n=== SCOREBOARD {model_id} ({run_summary['elapsed_seconds']}s) ===", flush=True)
    for tag, agg in (("Suite A (512)", sa_agg), ("MultiHop-RAG", mh_agg)):
        for a in ARM_NAMES_V3:
            r = agg["arms"][a]
            print(
                f"  [{tag:13s}] {a:24s}: acc={r['answerable_acc_pct']:5.1f}% "
                f"unans={r['unanswerable_abstention_pct']:5.1f}% ctx={r['avg_context_chars']:6.0f}c "
                f"capA/F={r['hit_cap_allowed_count']:2d}/{r['hit_cap_forced_count']:2d} "
                f"errFAns={r['unlabelled_errors_forced_ans_only']:3d} unansCertF={r['unans_certified_forced_count']:2d} "
                f"tok={r['total_tokens']/1000:6.1f}k ({r['token_ratio']:.2f}x)",
                flush=True,
            )

    safe = model_id.replace("/", "_")
    Path("/vol/results").mkdir(parents=True, exist_ok=True)
    Path(f"/vol/results/lmf_clp_v3_{safe}.json").write_text(json.dumps(run_summary, indent=2))
    Path(f"/vol/results/lmf_clp_v3_{safe}_rows.json").write_text(json.dumps(run_rows))
    vol.commit()
    return run_summary, run_rows


@app.local_entrypoint()
def main() -> None:
    t0 = time.perf_counter()
    models = ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B")
    handles = [run_model_v3_remote.spawn(m) for m in models]
    runs, rows = [], []
    for h in handles:
        rs, rw = h.get()
        runs.append(rs)
        rows.append(rw)

    res_dir = LOCAL_ROOT / "experiments" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    out_p = res_dir / "exp2_v3_h100_bf16_results.json"
    rows_p = res_dir / "exp2_v3_h100_bf16_results_rows.json"
    out_p.write_text(
        json.dumps(
            {
                "protocol": "exp2_v3_h100_bf16_11arm",
                "seeds_suite_a": [101, 102, 103, 104, 105],
                "elapsed_total_seconds": round(time.perf_counter() - t0, 1),
                "runs": runs,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    rows_p.write_text(json.dumps(rows), encoding="utf-8")
    print(f"Saved {out_p} and {rows_p} in {time.perf_counter()-t0:.1f}s")
