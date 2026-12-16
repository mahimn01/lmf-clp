"""Targeted Follow-Up Experiment (v2.1 — Resolving Round 2 PC Review Blockers B3, B4, B5, B6):

Executes on identical Suite A v2 (seeds 101..105, 150 queries) and Suite B v2 MultiHop-RAG (N=160, seed=2026)
using exact dataset builders and grading from `exp2_v2_overhaul_mlx.py`:
  1. Size-Matched Abstractive Scope Isolation (B3 & B4):
     - `Mono-Lattice-Matched`: tuple-scoped dossier targeted at >=1,400 chars (Suite A, max_tokens=450)
       and >=4,800 chars (MultiHop-RAG, max_tokens=1350), strictly matching extractive retrieval budgets.
     - `LMF-Summary-Matched`: per-document abstractive summaries targeted at matching total context
       chars (~1,400-1,600 Suite A; ~4,800-5,200 MultiHop-RAG), isolating per-document vs per-tuple
       scope while holding BOTH abstractive form AND character budget constant.
  2. Exact High-Cap Suite A Decode Audit (`max_tokens=512`, B6 & H1):
     - Under deterministic greedy decoding (temp=0), any query that terminated before max_tokens=210
       is bit-for-bit identical at max_tokens=512 (explicitly verified on 5 non-capped queries per model).
       We therefore replay every capped allowed/forced query from `exp2_v2_overhaul_results_rows.json`
       at max_tokens=512 across all existing Suite A arms to obtain the exact 512-token-cap result
       (and run `Mono-Lattice-Matched` and `LMF-Summary-Matched` directly at max_tokens=512).
  3. Abstention-Permitted No-Context Control on MultiHop-RAG (B5):
     - `No-Context-AllowAbstain` explicitly permits `FINAL: UNANSWERABLE` so null-abstention
       behavior is not forced by prompt omission.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from exp2_v2_overhaul_mlx import (
    PLAIN_SYS_ALLOWED,
    PLAIN_SYS_FORCED,
    PLAIN_SYS_MH_ALLOWED,
    build_multihop_rag_v2_suite,
    build_prose_ledger_nosup,
    build_prose_ledger_with_supersession,
    build_suite_a_v2_seed,
    bootstrap_ci_pct,
    grade_answer,
    run_gated_decode,
)
from lmf_clp.acl import ManualClock
from lmf_clp.bm25 import (
    build_bm25_document_chunks,
    build_bm25_nonoverlap_chunks,
    build_fulltext_view_and_window,
    join_bm25_document_chunks,
    select_bm25_window,
)
from lmf_clp.ledger import MergedLedgerView, join_document_ledgers, select_working_window
from lmf_clp.mlx_engine import LocalMlxGenerator
from lmf_clp.store import (
    ArtifactRegistry,
    ArtifactSpec,
    CostRecord,
    IsolatedPerUserStore,
    LmfStore,
    MonolithicLatticeStore,
    Part,
)

NOCTX_ALLOW_ABSTAIN_SYS = (
    "Answer the question concisely from general knowledge alone. "
    "Output ONLY `FINAL: <concise value, entity, or Yes/No>` on a single line. "
    "If you are unsure or lack sufficient information to answer accurately, output `FINAL: UNANSWERABLE`."
)


def _lmf_ingest_stats(store: LmfStore) -> tuple[int, float]:
    s = store.stats()
    return (
        int(s.get("component_prompt_tokens", 0)) + int(s.get("component_completion_tokens", 0)),
        float(s.get("component_wall_ms", 0.0)),
    )


def _summarize_arm_rows(
    arm: str,
    rows: list[dict[str, Any]],
    ingest_tokens: int,
    query_tokens: int,
    wall_ms: float,
    ctx_chars_sum: int,
) -> dict[str, Any]:
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    n_tot = len(rows)
    n_ans = len(ans)
    n_unans = len(unans)
    ans_flags = [int(bool(r["correct_allowed"])) for r in ans]
    acc, ci_lo, ci_hi = bootstrap_ci_pct(ans_flags)
    unans_abst = 100.0 * sum(1 for r in unans if r["abstained_allowed"]) / max(1, n_unans)
    cov_allowed = 100.0 * sum(1 for r in rows if not r["abstained_allowed"]) / max(1, n_tot)

    answered_all = [r for r in rows if not r["abstained_allowed"]]
    prec_all = 100.0 * sum(1 for r in answered_all if r["correct_allowed"]) / max(1, len(answered_all))
    answered_ans = [r for r in ans if not r["abstained_allowed"]]
    prec_ans = 100.0 * sum(1 for r in answered_ans if r["correct_allowed"]) / max(1, len(answered_ans))
    unans_cert_f = sum(1 for r in unans if r.get("certified_forced", True))
    ans_flagged_corr_f = sum(
        1 for r in ans if (not r.get("certified_forced", True)) and r.get("correct_forced", False)
    )

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in rows}):
        crows = [r for r in rows if r["category"] == cat]
        by_cat[cat] = {
            "n": len(crows),
            "correct": sum(1 for r in crows if r["correct_allowed"]),
            "acc_pct": round(100.0 * sum(1 for r in crows if r["correct_allowed"]) / max(1, len(crows)), 1),
        }

    return {
        "arm": arm,
        "n_total": n_tot,
        "n_answerable": n_ans,
        "n_unanswerable": n_unans,
        "answerable_acc_pct": round(acc, 1),
        "answerable_ci95": [round(ci_lo, 1), round(ci_hi, 1)],
        "unanswerable_abstention_pct": round(unans_abst, 1),
        "coverage_allowed_pct": round(cov_allowed, 1),
        "precision_answered_all_pct": round(prec_all, 1),
        "precision_answered_ans_pct": round(prec_ans, 1),
        "n_answered_all": len(answered_all),
        "n_answered_ans": len(answered_ans),
        "hit_cap_allowed_count": sum(1 for r in rows if r["hit_cap_allowed"]),
        "hit_cap_forced_count": sum(1 for r in rows if r["hit_cap_forced"]),
        "stale_final_allowed": sum(1 for r in ans if r["stale_final_allowed"]),
        "stale_anywhere_allowed": sum(1 for r in ans if r["stale_anywhere_allowed"]),
        "unlabelled_errors_allowed": sum(1 for r in rows if r["unlabelled_err_allowed"]),
        "unlabelled_errors_forced": sum(1 for r in rows if r["unlabelled_err_forced"]),
        "unlabelled_errors_forced_ans_only": sum(1 for r in ans if r["unlabelled_err_forced"]),
        "labelled_guesses_forced": sum(1 for r in rows if r["labelled_guess_forced"]),
        "unans_certified_forced_count": unans_cert_f,
        "ans_flagged_but_correct_forced": ans_flagged_corr_f,
        "avg_context_chars": round(ctx_chars_sum / max(1, n_tot), 1),
        "ingest_tokens": ingest_tokens,
        "query_tokens": query_tokens,
        "total_tokens": ingest_tokens + query_tokens,
        "wall_seconds": round(wall_ms / 1000.0, 1),
        "by_category": by_cat,
    }


def run_suite_a_followup(
    gen: LocalMlxGenerator,
    model_id: str,
    seeds: Sequence[int],
    existing_sa_rows: list[dict[str, Any]],
    max_tokens: int = 512,
    smoke_limit: int | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    # 1. Exact 512-cap replay of capped rows from existing Suite A v2 arms + 5-query greedy equivalence check
    replay_arms = (
        "Isolated-Full",
        "Isolated-Full+Gate",
        "LMF-BM25",
        "LMF-BM25-NoOverlap",
        "LMF-CLP-NoSup",
        "LMF-CLP-NoGate",
        "LMF-CLP",
    )
    existing_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for r in existing_sa_rows:
        if r["arm"] in replay_arms and r["seed"] in seeds:
            existing_by_key[(r["arm"], r["qid"])] = copy.deepcopy(r)

    new_arms = ("Mono-Lattice-Matched", "LMF-Summary-Matched")
    new_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in new_arms}
    ing_tok = {a: 0 for a in new_arms}
    q_tok = {a: 0 for a in new_arms}
    wall_ms = {a: 0.0 for a in new_arms}
    ctx_chars = {a: 0 for a in new_arms}

    greedy_eq_checked = 0
    greedy_eq_matched = 0
    replayed_allowed = 0
    replayed_forced = 0

    for seed in seeds:
        acl, docs_v1, docs_v2, queries, _ = build_suite_a_v2_seed(seed)
        if smoke_limit is not None:
            queries = queries[:smoke_limit]
        clock = ManualClock(1000.0)
        sup_log: list[dict[str, Any]] = []

        def _sum_matched(_k: str, doc_id: str, _v: int, text: str) -> tuple[bytes, CostRecord]:
            sys_s = (
                "Write a comprehensive factual digest (~125-145 words, ~800 chars) of this document. "
                "Preserve EVERY variable name, numeric constant, timeout, threshold, policy limit, and currently "
                "active setting (clearly distinguishing final Thursday rollout settings from superseded Monday/Tuesday ones)."
            )
            out = gen.generate(sys_s, f"Document `{doc_id}`:\n{text[:5000]}", max_tokens=240)
            return out.text.strip().encode("utf-8"), out.cost

        def _sum_join(_k: str, parts: list[Part] | tuple[Part, ...]) -> bytes:
            return "\n\n".join(f"### {p.doc_id} (v{p.version})\n{p.payload.decode('utf-8')}" for p in parts).encode("utf-8")

        def _clp_sup(_k: str, doc_id: str, version: int, text: str) -> tuple[bytes, CostRecord]:
            return build_prose_ledger_with_supersession(doc_id, version, text, gen, sup_log=sup_log)

        reg = ArtifactRegistry(
            [
                ArtifactSpec("summary_matched", _sum_matched, _sum_join),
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
                ArtifactSpec("clp_nosup", lambda _k, d, v, t: build_prose_ledger_nosup(d, v, t), join_document_ledgers),
                ArtifactSpec("clp_ledger", _clp_sup, join_document_ledgers),
            ]
        )

        def _raw_tuple(docs: Sequence[tuple[str, int, str]]) -> bytes:
            return "\n\n".join(f"### {d} (v{v})\n{t}" for d, v, t in docs).encode("utf-8")

        def _mono_matched(docs: Sequence[tuple[str, int, str]]) -> tuple[bytes, CostRecord]:
            raw_ctx = "\n\n".join(f"### {d} (v{v})\n{t}" for d, v, t in docs)
            sys_m = (
                "Build a comprehensive shared multi-document factual dossier (~240-270 words, ~1,500 chars) "
                "covering ALL provided files. List EVERY exact variable name, numeric constant, policy limit, "
                "and currently active operational setting from each file verbatim (omit superseded Monday/Tuesday settings)."
            )
            out = gen.generate(sys_m, raw_ctx[:8000], max_tokens=380)
            return out.text.strip().encode("utf-8"), out.cost

        iso_store = IsolatedPerUserStore(acl=acl, user_compute=_raw_tuple, clock=clock)
        mono_store = MonolithicLatticeStore(acl=acl, mono_compute=_mono_matched, clock=clock)
        sum_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)
        bm25_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)
        bm25_no_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)
        clp_ns_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)
        clp_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)

        for d, txt in sorted(docs_v1.items()):
            iso_store.put_document(d, txt)
            mono_store.put_document(d, txt)
            for st in (sum_store, bm25_store, bm25_no_store, clp_ns_store, clp_store):
                st.put_document(d, txt, precompute=False)

        v2_applied = False
        for item in queries:
            if item.phase == "v2" and not v2_applied:
                for d, txt2 in sorted(docs_v2.items()):
                    iso_store.put_document(d, txt2)
                    mono_store.put_document(d, txt2)
                    for st in (sum_store, bm25_store, bm25_no_store, clp_ns_store, clp_store):
                        st.put_document(d, txt2, precompute=False)
                v2_applied = True

            # Part A: New size-matched abstractive arms at max_tokens=512
            for arm in new_arms:
                if arm == "Mono-Lattice-Matched":
                    ctx = mono_store.query(item.principal, item.doc_ids).payload.decode("utf-8")
                else:
                    ctx = sum_store.query(item.principal, item.doc_ids, kind="summary_matched").payload.decode("utf-8")
                ctx_chars[arm] += len(ctx)
                up = f"{ctx}\n\nQuestion: {item.question}"
                oa = gen.generate(PLAIN_SYS_ALLOWED, up, max_tokens=max_tokens)
                of = gen.generate(PLAIN_SYS_FORCED, up, max_tokens=max_tokens)
                q_tok[arm] += oa.cost.prompt_tokens + oa.cost.completion_tokens
                wall_ms[arm] += oa.cost.wall_ms
                ga_res = grade_answer(oa.text.strip(), item, raw_full=oa.text)
                gf_res = grade_answer(of.text.strip(), item, raw_full=of.text)
                new_rows[arm].append(
                    {
                        "qid": item.qid,
                        "template_id": item.template_id,
                        "suite": "suite_a_followup",
                        "seed": item.seed,
                        "arm": arm,
                        "category": item.category,
                        "answerable": item.answerable,
                        "gold": item.gold_answer,
                        "pred_allowed": oa.text.strip(),
                        "pred_forced": of.text.strip(),
                        "comp_toks_allowed": oa.cost.completion_tokens,
                        "hit_cap_allowed": oa.cost.completion_tokens >= max_tokens,
                        "comp_toks_forced": of.cost.completion_tokens,
                        "hit_cap_forced": of.cost.completion_tokens >= max_tokens,
                        "certified_forced": True,
                        "correct_allowed": ga_res["correct"],
                        "correct_forced": gf_res["correct"],
                        "abstained_allowed": ga_res["abstained"],
                        "stale_final_allowed": ga_res["stale_final"],
                        "stale_anywhere_allowed": ga_res["stale_anywhere"],
                        "unlabelled_err_allowed": (not ga_res["correct"]) and (not ga_res["abstained"]),
                        "unlabelled_err_forced": (not gf_res["correct"]),
                        "labelled_guess_forced": False,
                    }
                )

            # Part B: Exact 512-cap replay for any existing arm row that hit cap_210 (plus 5-row greedy check)
            for arm in replay_arms:
                row = existing_by_key.get((arm, item.qid))
                if row is None:
                    continue
                # Ensure correct_forced is populated for every row (from existing pred_forced)
                if "correct_forced" not in row:
                    row["correct_forced"] = grade_answer(
                        row["pred_forced"], item, raw_full=row.get("raw_forced", row["pred_forced"])
                    )["correct"]
                need_a = bool(row.get("hit_cap_allowed"))
                need_f = bool(row.get("hit_cap_forced"))
                do_eq = (arm == "Isolated-Full") and (not need_a) and greedy_eq_checked < 5
                if not (need_a or need_f or do_eq):
                    continue

                if arm in ("Isolated-Full", "LMF-BM25", "LMF-BM25-NoOverlap", "LMF-CLP-NoSup", "LMF-CLP-NoGate"):
                    if arm == "Isolated-Full":
                        ctx = iso_store.query(item.principal, item.doc_ids).payload.decode("utf-8")
                    elif arm == "LMF-BM25":
                        b_view = MergedLedgerView.from_bytes(bm25_store.query(item.principal, item.doc_ids, kind="bm25_chunks").payload)
                        ctx = select_bm25_window(b_view, item.question, max_chunks=20, max_context_chars=1400).formatted_context
                    elif arm == "LMF-BM25-NoOverlap":
                        b_view = MergedLedgerView.from_bytes(bm25_no_store.query(item.principal, item.doc_ids, kind="bm25_nooverlap").payload)
                        ctx = select_bm25_window(b_view, item.question, max_chunks=20, max_context_chars=1400).formatted_context
                    elif arm == "LMF-CLP-NoSup":
                        c_view = MergedLedgerView.from_bytes(clp_ns_store.query(item.principal, item.doc_ids, kind="clp_nosup").payload)
                        ctx = select_working_window(c_view, item.question, max_spans=28, include_certificates=False, max_context_chars=1400, include_symbol_in_bm25=False).formatted_context
                    else:
                        c_view = MergedLedgerView.from_bytes(clp_store.query(item.principal, item.doc_ids, kind="clp_ledger").payload)
                        ctx = select_working_window(c_view, item.question, max_spans=28, include_certificates=False, max_context_chars=1400, include_symbol_in_bm25=False).formatted_context

                    up = f"{ctx}\n\nQuestion: {item.question}"
                    if do_eq:
                        oeq = gen.generate(PLAIN_SYS_ALLOWED, up, max_tokens=max_tokens)
                        greedy_eq_checked += 1
                        if oeq.text.strip() == row["pred_allowed"]:
                            greedy_eq_matched += 1
                    if need_a:
                        oa = gen.generate(PLAIN_SYS_ALLOWED, up, max_tokens=max_tokens)
                        replayed_allowed += 1
                        ga_res = grade_answer(oa.text.strip(), item, raw_full=oa.text)
                        row["pred_allowed"] = oa.text.strip()
                        row["comp_toks_allowed"] = oa.cost.completion_tokens
                        row["hit_cap_allowed"] = oa.cost.completion_tokens >= max_tokens
                        row["correct_allowed"] = ga_res["correct"]
                        row["abstained_allowed"] = ga_res["abstained"]
                        row["stale_final_allowed"] = ga_res["stale_final"]
                        row["stale_anywhere_allowed"] = ga_res["stale_anywhere"]
                        row["unlabelled_err_allowed"] = (not ga_res["correct"]) and (not ga_res["abstained"])
                    if need_f:
                        of = gen.generate(PLAIN_SYS_FORCED, up, max_tokens=max_tokens)
                        replayed_forced += 1
                        gf_res = grade_answer(of.text.strip(), item, raw_full=of.text)
                        row["pred_forced"] = of.text.strip()
                        row["comp_toks_forced"] = of.cost.completion_tokens
                        row["hit_cap_forced"] = of.cost.completion_tokens >= max_tokens
                        row["correct_forced"] = gf_res["correct"]
                        row["unlabelled_err_forced"] = not gf_res["correct"]
                else:
                    if arm == "Isolated-Full+Gate":
                        res = iso_store.query(item.principal, item.doc_ids)
                        docs_live = [
                            (d_id, ver, docs_v2[d_id] if (v2_applied and d_id in docs_v2) else docs_v1[d_id])
                            for d_id, ver in res.versions
                        ]
                        view, win = build_fulltext_view_and_window(docs_live)
                    else:
                        view = MergedLedgerView.from_bytes(clp_store.query(item.principal, item.doc_ids, kind="clp_ledger").payload)
                        win = select_working_window(view, item.question, max_spans=28, include_certificates=False, max_context_chars=1400, include_symbol_in_bm25=False)
                    if need_a:
                        ga = run_gated_decode(gen, view, win, item.question, forced=False, max_tokens=max_tokens)
                        replayed_allowed += 1
                        ga_res = grade_answer(ga["answer"], item, raw_full=ga["raw_text"])
                        row["pred_allowed"] = ga["answer"]
                        row["comp_toks_allowed"] = ga["completion_tokens"]
                        row["hit_cap_allowed"] = ga["hit_max_tokens"]
                        row["correct_allowed"] = ga_res["correct"]
                        row["abstained_allowed"] = ga_res["abstained"]
                        row["unlabelled_err_allowed"] = (not ga_res["correct"]) and (not ga_res["abstained"]) and ga["certified"]
                    if need_f:
                        gf = run_gated_decode(gen, view, win, item.question, forced=True, max_tokens=max_tokens)
                        replayed_forced += 1
                        gf_res = grade_answer(gf["answer"], item, raw_full=gf["raw_text"])
                        row["pred_forced"] = gf["answer"]
                        row["comp_toks_forced"] = gf["completion_tokens"]
                        row["hit_cap_forced"] = gf["hit_max_tokens"]
                        row["certified_forced"] = gf["certified"]
                        row["correct_forced"] = gf_res["correct"]
                        row["unlabelled_err_forced"] = (not gf_res["correct"]) and gf["certified"]
                        row["labelled_guess_forced"] = not gf["certified"]

        ing_tok["Mono-Lattice-Matched"] += mono_store.prompt_tokens + mono_store.completion_tokens
        wall_ms["Mono-Lattice-Matched"] += mono_store.wall_ms
        s_ing, s_wms = _lmf_ingest_stats(sum_store)
        ing_tok["LMF-Summary-Matched"] += s_ing
        wall_ms["LMF-Summary-Matched"] += s_wms
        print(f"  [Suite A follow-up] seed {seed} done.", flush=True)

    summary: dict[str, dict[str, Any]] = {}
    flat_rows: list[dict[str, Any]] = []
    for arm in new_arms:
        summary[arm] = _summarize_arm_rows(arm, new_rows[arm], ing_tok[arm], q_tok[arm], wall_ms[arm], ctx_chars[arm])
        flat_rows.extend(new_rows[arm])
    for arm in replay_arms:
        arows = [v for (a, _), v in sorted(existing_by_key.items()) if a == arm]
        if smoke_limit is not None:
            valid_qids = {r["qid"] for r in new_rows["Mono-Lattice-Matched"]}
            arows = [r for r in arows if r["qid"] in valid_qids]
        summary[f"{arm}-512"] = _summarize_arm_rows(f"{arm}-512", arows, 0, 0, 0.0, 0)
        for r in arows:
            rc = copy.deepcopy(r)
            rc["arm"] = f"{arm}-512"
            flat_rows.append(rc)

    for k, s in summary.items():
        print(
            f"  [Suite A 512] {k:24s}: acc={s['answerable_acc_pct']:5.1f}% ctx={s['avg_context_chars']:6.0f} "
            f"capA={s['hit_cap_allowed_count']:2d} capF={s['hit_cap_forced_count']:2d} "
            f"errF={s['unlabelled_errors_forced']:2d} errFAns={s['unlabelled_errors_forced_ans_only']:2d} "
            f"unansCertF={s['unans_certified_forced_count']:2d} precAns={s['precision_answered_ans_pct']:5.1f}%",
            flush=True,
        )
    meta = {
        "greedy_eq_checked": greedy_eq_checked,
        "greedy_eq_matched": greedy_eq_matched,
        "replayed_allowed_capped": replayed_allowed,
        "replayed_forced_capped": replayed_forced,
    }
    print(f"  [Suite A 512 meta] {meta}", flush=True)
    return summary, flat_rows, meta


def run_multihop_followup(
    gen: LocalMlxGenerator,
    n_per_type: int = 40,
    n_null: int = 40,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    acl, docs_v1, queries, _ = build_multihop_rag_v2_suite(
        ROOT, seed=2026, n_per_ans_type=n_per_type, n_null=n_null
    )
    arms = (
        "No-Context-AllowAbstain",
        "Mono-Lattice-Matched",
        "LMF-Summary-Matched",
    )
    all_rows: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    ing_tok = {a: 0 for a in arms}
    q_tok = {a: 0 for a in arms}
    wall_ms = {a: 0.0 for a in arms}
    ctx_chars = {a: 0 for a in arms}

    clock = ManualClock(1000.0)

    def _sum_matched(_k: str, doc_id: str, _v: int, text: str) -> tuple[bytes, CostRecord]:
        sys_s = (
            "Write a comprehensive factual bulleted dossier (~260-300 words, ~1,750 chars) of this news article. "
            "Include the exact headline, source publication, exact publication date, every named entity, "
            "quantitative figure, quote, event timeline, and core factual claim so downstream multi-hop comparison "
            "and temporal questions can be answered accurately."
        )
        out = gen.generate(sys_s, f"Article `{doc_id}`:\n{text[:10000]}", max_tokens=460)
        return out.text.strip().encode("utf-8"), out.cost

    def _sum_join(_k: str, parts: list[Part] | tuple[Part, ...]) -> bytes:
        return "\n\n".join(f"### {p.doc_id} (v{p.version})\n{p.payload.decode('utf-8')}" for p in parts).encode("utf-8")

    def _mono_matched(docs: Sequence[tuple[str, int, str]]) -> tuple[bytes, CostRecord]:
        k = max(1, len(docs))
        per_doc_in = 30000 // k
        balanced_ctx = "\n\n".join(f"### {d} (v{v})\n{t[:per_doc_in]}" for d, v, t in docs)
        b_per = {2: 9, 3: 7, 4: 6}.get(k, max(5, round(22 / k)))
        w_per = max(190, round(770 / k))
        sys_mono = (
            f"Build a comprehensive factual memory dossier (~750-820 words, ~4,900-5,300 chars total) "
            f"covering ALL {k} provided articles evenly. Write {b_per} detailed factual bullets (~{w_per} words) "
            f"for EACH of the {k} articles (preserving its exact title, source, publication date, named entities, "
            "numbers, event dates, and claims), followed by 2 cross-article synthesis bullets."
        )
        out = gen.generate(sys_mono, balanced_ctx, max_tokens=1150)
        return out.text.strip().encode("utf-8"), out.cost

    reg = ArtifactRegistry([ArtifactSpec("summary_matched", _sum_matched, _sum_join)])
    mono_store = MonolithicLatticeStore(acl=acl, mono_compute=_mono_matched, clock=clock)
    sum_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)

    for d, txt in sorted(docs_v1.items()):
        mono_store.put_document(d, txt)
        sum_store.put_document(d, txt, precompute=False)

    for q_idx, item in enumerate(queries, start=1):
        for arm in arms:
            if arm == "No-Context-AllowAbstain":
                oa = gen.generate(NOCTX_ALLOW_ABSTAIN_SYS, f"Question: {item.question}", max_tokens=64)
                ctx_len = 0
            elif arm == "Mono-Lattice-Matched":
                ctx = mono_store.query(item.principal, item.doc_ids).payload.decode("utf-8")
                ctx_len = len(ctx)
                oa = gen.generate(PLAIN_SYS_MH_ALLOWED, f"{ctx}\n\nQuestion: {item.question}", max_tokens=64)
            else:
                ctx = sum_store.query(item.principal, item.doc_ids, kind="summary_matched").payload.decode("utf-8")
                ctx_len = len(ctx)
                oa = gen.generate(PLAIN_SYS_MH_ALLOWED, f"{ctx}\n\nQuestion: {item.question}", max_tokens=64)

            ctx_chars[arm] += ctx_len
            q_tok[arm] += oa.cost.prompt_tokens + oa.cost.completion_tokens
            wall_ms[arm] += oa.cost.wall_ms
            pred_a = oa.text.strip()
            comp_a = oa.cost.completion_tokens
            cap_a = comp_a >= 64
            ga_res = grade_answer(pred_a, item, raw_full=oa.text)
            unlab_a = (not ga_res["correct"]) and (not ga_res["abstained"])
            all_rows[arm].append(
                {
                    "qid": item.qid,
                    "template_id": item.template_id,
                    "suite": "multihop_rag_followup",
                    "seed": item.seed,
                    "arm": arm,
                    "category": item.category,
                    "answerable": item.answerable,
                    "gold": item.gold_answer,
                    "pred_allowed": pred_a,
                    "pred_forced": pred_a,
                    "comp_toks_allowed": comp_a,
                    "hit_cap_allowed": cap_a,
                    "comp_toks_forced": comp_a,
                    "hit_cap_forced": cap_a,
                    "certified_forced": True,
                    "correct_allowed": ga_res["correct"],
                    "correct_forced": ga_res["correct"],
                    "abstained_allowed": ga_res["abstained"],
                    "stale_final_allowed": ga_res["stale_final"],
                    "stale_anywhere_allowed": ga_res["stale_anywhere"],
                    "unlabelled_err_allowed": unlab_a,
                    "unlabelled_err_forced": unlab_a,
                    "labelled_guess_forced": False,
                }
            )
        if q_idx % 40 == 0 or q_idx == len(queries):
            print(f"  [MultiHop Followup] {q_idx}/{len(queries)} done.", flush=True)

    ing_tok["Mono-Lattice-Matched"] += mono_store.prompt_tokens + mono_store.completion_tokens
    wall_ms["Mono-Lattice-Matched"] += mono_store.wall_ms
    s_ing, s_wms = _lmf_ingest_stats(sum_store)
    ing_tok["LMF-Summary-Matched"] += s_ing
    wall_ms["LMF-Summary-Matched"] += s_wms

    summary = {}
    flat_rows: list[dict[str, Any]] = []
    for arm in arms:
        summary[arm] = _summarize_arm_rows(arm, all_rows[arm], ing_tok[arm], q_tok[arm], wall_ms[arm], ctx_chars[arm])
        flat_rows.extend(all_rows[arm])
        s = summary[arm]
        print(
            f"  [MultiHop] {arm:24s}: acc={s['answerable_acc_pct']:5.1f}% [{s['answerable_ci95'][0]}, {s['answerable_ci95'][1]}] "
            f"null={s['unanswerable_abstention_pct']:5.1f}% ctx={s['avg_context_chars']:6.0f} "
            f"ing={s['ingest_tokens']/1e3:5.1f}k q={s['query_tokens']/1e3:5.1f}k tot={s['total_tokens']/1e3:5.1f}k t={s['wall_seconds']:.0f}s",
            flush=True,
        )
    return summary, flat_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=["mlx-community/Qwen3.5-4B-4bit", "mlx-community/Qwen3.5-9B-4bit"],
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103, 104, 105])
    ap.add_argument("--n-mh-per-type", type=int, default=40)
    ap.add_argument("--n-mh-null", type=int, default=40)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Preserve already-completed models in --out and skip them.")
    ap.add_argument("--out", default="experiments/results/exp2_v2_followup_results.json")
    args = ap.parse_args()

    existing_rows_all = json.loads(
        (ROOT / "experiments" / "results" / "exp2_v2_overhaul_results_rows.json").read_text(encoding="utf-8")
    )
    existing_by_model = {r["model_id"]: r["suite_a_rows"] for r in existing_rows_all}

    seeds = [101] if args.smoke else list(args.seeds)
    models = [args.models[0]] if args.smoke else list(args.models)
    n_mh_t = 2 if args.smoke else args.n_mh_per_type
    n_mh_n = 2 if args.smoke else args.n_mh_null
    smoke_lim = 6 if args.smoke else None

    out_path = ROOT / args.out
    rows_path = out_path.with_name(out_path.stem + "_rows.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    saved_rows: list[dict[str, Any]] = []
    done_models: set[str] = set()
    if args.resume and out_path.exists() and rows_path.exists():
        prev_out = json.loads(out_path.read_text(encoding="utf-8"))
        prev_rows = json.loads(rows_path.read_text(encoding="utf-8"))
        runs = list(prev_out.get("runs", []))
        saved_rows = list(prev_rows)
        done_models = {r["model_id"] for r in runs}
        print(f"Resuming from existing checkpoint; skipping completed models: {sorted(done_models)}", flush=True)

    t0 = time.perf_counter()

    for model_id in models:
        if model_id in done_models:
            continue
        print(f"\n=== Loading {model_id} ===", flush=True)
        gen = LocalMlxGenerator(model_id=model_id)
        sa_sum, sa_rows, sa_meta = run_suite_a_followup(
            gen,
            model_id=model_id,
            seeds=seeds,
            existing_sa_rows=existing_by_model[model_id],
            max_tokens=512,
            smoke_limit=smoke_lim,
        )
        mh_sum, mh_rows = run_multihop_followup(gen, n_per_type=n_mh_t, n_null=n_mh_n)
        runs.append(
            {
                "model_id": model_id,
                "model_revision": gen.commit_sha,
                "suite_a_followup_meta": sa_meta,
                "suite_a_followup_512": sa_sum,
                "multihop_followup": mh_sum,
            }
        )
        saved_rows.append(
            {
                "model_id": model_id,
                "suite_a_followup_rows": sa_rows,
                "multihop_followup_rows": mh_rows,
            }
        )
        payload = {
            "protocol": "exp2_v2_followup_b3_b4_b5_b6",
            "seeds_suite_a": list(seeds),
            "elapsed_seconds": round(time.perf_counter() - t0, 1),
            "runs": runs,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        rows_path.write_text(json.dumps(saved_rows, indent=2), encoding="utf-8")
        del gen

    print(f"\nSaved follow-up results to {out_path} in {round(time.perf_counter() - t0, 1)}s", flush=True)


if __name__ == "__main__":
    main()
