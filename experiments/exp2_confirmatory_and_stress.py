"""Confirmatory out-of-sample evaluation (seed=20261208) + Isolated-CLP + 60-query Stress Suite.

Addresses reviewer feedback without modifying a single character of the frozen Amendment 1
prompts, ledger builder, or verifier:
  1. Confirmatory Core-144 on a fresh seed (seed=20261208) across 6 arms:
       Isolated-Full, Mono-Lattice, LMF-Summary, LMF-CLP-NoGate, Isolated-CLP (new), and LMF-CLP.
     Records explicit verified coverage %, abstention %, labelled unverified guesses in forced mode,
     unlabelled wrong answers, ingestion vs. query tokens, and wall-clock latency ratios.
  2. Stress-60 Out-of-Template & Prose-Ingestion Suite (seed=20261208) across 4 arms
     (Isolated-Full, LMF-CLP-NoGate, Isolated-CLP, LMF-CLP) testing four un-tuned failure modes:
       - prose_untagged (n=24): pure multi-paragraph English postmortems & runbooks with ZERO
         [seq=n] markers and ZERO key=value lines, queried by 6 distinct teammates per subsystem
         so LLM prose claim extraction is required on every document (testing LMF vs Isolated-CLP
         ingestion sharing when per-document extraction is expensive).
       - natural_no_backticks (n=12): plain English questions with zero backticks and zero dotted
         identifier paths.
       - far_near_miss (n=12): unanswerable questions whose target names have edit distance >= 6
         and < 2 shared sub-tokens with any real symbol (outside the near-miss heuristic).
       - three_operand_arith (n=12): three-number arithmetic (a - b + c) outside the two-operand
         verifier closure {a, b, a+b, a-b, b-a, |a-b|}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
from sklearn.linear_model import LogisticRegression

from exp2_stageb_mlx import (
    CLP_SYNTH_SYS_ALLOWED,
    CLP_SYNTH_SYS_FORCED,
    PLAIN_SYS_ALLOWED,
    PLAIN_SYS_FORCED,
    PROSE_CLAIM_EXTRACT_SYS,
    SUBSYSTEMS,
    SUMMARY_INGEST_SYS,
    QueryItem,
    build_benchmark,
    grade_prediction,
    mcnemar_exact_p,
)
from lmf_clp.acl import InMemoryAcl, ManualClock
from lmf_clp.ledger import (
    AddressedSpan,
    ClaimRecord,
    ClpDocumentLedger,
    MergedLedgerView,
    build_document_ledger,
    join_document_ledgers,
    normalize_ws,
    select_working_window,
    sha256_text,
)
from lmf_clp.mlx_engine import LocalMlxGenerator
from lmf_clp.store import (
    ArtifactRegistry,
    ArtifactSpec,
    CostRecord,
    IsolatedPerUserStore,
    LmfStore,
    MonolithicLatticeStore,
    Part,
    Refused,
    canonical_json,
)
from lmf_clp.verify import (
    compute_ece_aurc,
    parse_structured_response,
    verify_and_score,
)


def holm_adjust_exact(pvals: list[float]) -> list[float]:
    """Holm-Bonferroni step-down adjustment preserving full float64 precision."""
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def _copy_acl(src: InMemoryAcl, doc_map: dict[str, str]) -> InMemoryAcl:
    dst = InMemoryAcl()
    grp_map = src.groups()
    user_grps: dict[str, set[str]] = {u: set() for u in src.users()}
    for g, members in grp_map.items():
        for u in members:
            user_grps[u].add(g)
    for u, gs in user_grps.items():
        dst.add_user(u, gs)
    for d in doc_map:
        dst.set_doc_acl(d, set(src._doc_acl.get(d, set())))
    return dst


def _make_clp_component_fn(gen: LocalMlxGenerator):
    def compute_clp_component(_kind: str, doc_id: str, version: int, text: str) -> tuple[bytes, CostRecord]:
        base_ledger = build_document_ledger(doc_id, version, text)
        cost = CostRecord(0, 0, 0.1)
        if doc_id.endswith(".md"):
            out = gen.generate(PROSE_CLAIM_EXTRACT_SYS, text, max_tokens=130)
            cost = out.cost
            extra_spans = list(base_ledger.spans)
            extra_claims = list(base_ledger.claims)
            try:
                s_idx = out.text.find("[")
                e_idx = out.text.rfind("]")
                if s_idx != -1 and e_idx > s_idx:
                    extracted = json.loads(out.text[s_idx : e_idx + 1])
                    norm_doc = normalize_ws(text)
                    for idx_c, entry in enumerate(extracted):
                        if not isinstance(entry, dict):
                            continue
                        q_str = normalize_ws(str(entry.get("quote", "")))
                        if len(q_str) >= 12 and q_str in norm_doc:
                            svc = str(entry.get("service", "")).strip()
                            attr = str(entry.get("attribute", "")).strip().lower().replace(" ", "_")
                            val_s = str(entry.get("value", "")).strip()
                            if svc and attr and val_s:
                                c_sha = sha256_text(q_str)
                                sid = f"{doc_id}@{version}:llm{idx_c}#{c_sha[:10]}"
                                sym = f"service.{svc}.{attr}"
                                if not any(c.subject == sym and c.value_str == val_s for c in extra_claims):
                                    extra_spans.append(AddressedSpan(sid, doc_id, version, 1, 1, c_sha, sym, q_str))
                                    extra_claims.append(
                                        ClaimRecord(
                                            sym,
                                            attr,
                                            val_s,
                                            sid,
                                            doc_id,
                                            version,
                                            c_sha,
                                            q_str,
                                            version * 1000 + idx_c,
                                        )
                                    )
            except Exception:
                pass
            base_ledger = ClpDocumentLedger(
                doc_id=doc_id,
                version=version,
                doc_sha256=base_ledger.doc_sha256,
                merkle_root=base_ledger.merkle_root,
                spans=tuple(extra_spans),
                claims=tuple(extra_claims),
            )
        return base_ledger.to_bytes(), cost

    return compute_clp_component


def _summarize_rows(
    arm: str,
    allowed_rows: list[dict],
    forced_rows: list[dict],
    *,
    comp_tok: int,
    query_tok: int,
    comp_n: int,
    arity_total: int,
    leak_count: int,
    refused_cache_touches: int,
    calib_summary: dict | None,
    elapsed_s: float,
    categories: tuple[str, ...],
) -> dict:
    ans_allowed = [r for r in allowed_rows if r["answerable"]]
    unans_allowed = [r for r in allowed_rows if not r["answerable"]]
    ans_forced = [r for r in forced_rows if r["answerable"]]

    unlabelled_errors_allowed = sum(1 for r in allowed_rows if r["wrong_answer"] and not r["unverified_guess"])
    unlabelled_errors_forced = sum(1 for r in forced_rows if r["wrong_answer"] and not r["unverified_guess"])
    labelled_guesses_forced = sum(1 for r in forced_rows if r["unverified_guess"])
    verified_correct_forced = sum(1 for r in ans_forced if r["correct"] and not r["unverified_guess"])

    near_miss_fab_allowed = sum(1 for r in unans_allowed if r["wrong_answer"] and not r["unverified_guess"])
    near_miss_fab_forced = sum(
        1 for r in forced_rows if (not r["answerable"]) and r["wrong_answer"] and not r["unverified_guess"]
    )

    abstained_all_allowed = sum(1 for r in allowed_rows if r["abstained"])
    abstained_ans_allowed = sum(1 for r in ans_allowed if r["abstained"])

    cat_acc: dict[str, float] = {}
    for cat in categories:
        c_rows = [r for r in allowed_rows if r["category"] == cat]
        if c_rows:
            cat_acc[f"{cat}_acc_pct"] = round(100.0 * sum(r["correct"] for r in c_rows) / len(c_rows), 2)

    post_allowed = [r for r in allowed_rows if r["category"] == "post_edit"]
    stale_pct = (
        round(100.0 * sum(r["stale_error"] for r in post_allowed) / len(post_allowed), 2)
        if post_allowed
        else 0.0
    )

    total_tok = comp_tok + query_tok
    eff_rho = (
        round(query_tok / (arity_total * max(comp_tok / comp_n, 1.0)), 4)
        if comp_n > 0 and comp_tok > 0
        else None
    )

    out = {
        "arm": arm,
        "total_queries": len(allowed_rows),
        "answerable_n": len(ans_allowed),
        "unanswerable_n": len(unans_allowed),
        "answerable_acc_pct": round(
            100.0 * sum(r["correct"] for r in ans_allowed) / max(len(ans_allowed), 1), 2
        ),
        **cat_acc,
        "stale_error_pct": stale_pct,
        "near_miss_abstention_pct": round(
            100.0 * sum(r["abstained"] for r in unans_allowed) / max(len(unans_allowed), 1), 2
        ),
        "overall_coverage_allowed_pct": round(
            100.0 * (len(allowed_rows) - abstained_all_allowed) / max(len(allowed_rows), 1), 2
        ),
        "overall_abstention_allowed_pct": round(
            100.0 * abstained_all_allowed / max(len(allowed_rows), 1), 2
        ),
        "answerable_abstention_allowed_pct": round(
            100.0 * abstained_ans_allowed / max(len(ans_allowed), 1), 2
        ),
        "unlabelled_errors_allowed": unlabelled_errors_allowed,
        "unlabelled_errors_forced": unlabelled_errors_forced,
        "labelled_guesses_forced": labelled_guesses_forced,
        "labelled_guesses_forced_pct": round(
            100.0 * labelled_guesses_forced / max(len(forced_rows), 1), 2
        ),
        "verified_correct_forced_on_answerable_pct": round(
            100.0 * verified_correct_forced / max(len(ans_forced), 1), 2
        ),
        "near_miss_fabrications_allowed": near_miss_fab_allowed,
        "near_miss_fabrications_forced": near_miss_fab_forced,
        "component_ingest_tokens": comp_tok,
        "synthesis_query_tokens": query_tok,
        "total_llm_tokens": total_tok,
        "component_computes": comp_n,
        "effective_rho": eff_rho,
        "leak_count": leak_count,
        "refused_cache_lookups": refused_cache_touches,
        "calibration_oof": calib_summary,
        "wall_seconds": elapsed_s,
        "mean_query_ms": round(1000.0 * elapsed_s / max(len(allowed_rows), 1), 1),
    }
    return out


def build_stress_suite(seed: int = 20261208) -> tuple[InMemoryAcl, dict[str, str], list[QueryItem]]:
    """Build 60-query out-of-template stress & prose-ingestion suite without tuning CLP heuristics."""
    acl, docs_v1, _, _, _ = build_benchmark(seed=seed)
    rng = random.Random(seed + 99)

    # Reconstruct subsystem values deterministically from docs_v1 so queries match the exact corpus
    sub_consts: dict[str, dict[str, int]] = {}
    for sub in SUBSYSTEMS:
        c_map: dict[str, int] = {}
        for fn in (f"{sub}/limits.py", f"{sub}/policy.yaml"):
            for line in docs_v1[fn].splitlines():
                if "=" in line and not line.strip().startswith(("def ", "return ", "if ", '"""', "#")):
                    k, v = line.split("=", 1)
                    k_s, v_s = k.strip(), v.strip()
                    if v_s.isdigit():
                        c_map[k_s] = int(v_s)
                elif ":" in line and not line.strip().startswith("#"):
                    k, v = line.split(":", 1)
                    k_s, v_s = k.strip(), v.strip()
                    if v_s.isdigit():
                        c_map[k_s] = int(v_s)
        sub_consts[sub] = c_map

    # Add 8 pure-prose documents (zero [seq=n] tags, zero key=value lines) across 4 subsystems
    prose_docs = dict(docs_v1)
    prose_vals: dict[str, tuple[int, int]] = {}
    for sub in SUBSYSTEMS[:4]:
        cooldown_sec = rng.randrange(35, 95, 5)
        quorum_nodes = rng.randrange(3, 9, 2)
        prose_vals[sub] = (cooldown_sec, quorum_nodes)

        d_pm = f"{sub}/postmortem_narrative.md"
        d_rc = f"{sub}/rollout_charter.md"
        acl.set_doc_acl(d_pm, {f"team_{sub}"})
        acl.set_doc_acl(d_rc, {"all_eng"})

        prose_docs[d_pm] = (
            f"# Quarterly Reliability Postmortem for {sub.title()} Infrastructure\n\n"
            f"During the February traffic surge, ingress proxies forwarding requests to the "
            f"{sub}-router cluster experienced transient connection drops when upstream workers "
            f"restarted simultaneously across availability zones. Post-incident packet captures "
            f"confirmed that rapid leader re-election amplified tail latency across regional pools.\n\n"
            f"Following review by the site reliability committee, engineers updated the production "
            f"mesh so that the {sub}-router service enforces a failover cooldown of {cooldown_sec} "
            f"seconds between consecutive shard migrations. All on-call engineers should confirm "
            f"this delay before approving manual traffic shifts.\n"
        )
        prose_docs[d_rc] = (
            f"# Multi-Region Deployment Charter ({sub.title()})\n\n"
            f"Every stateful storage ring backing the {sub}-router service distributes replicas "
            f"across isolated fault domains to tolerate rack-level power maintenance without dropping "
            f"committed transactions. Operators must never bypass consensus checks during canary "
            f"promotions.\n\n"
            f"Under the current production charter, the {sub}-router service requires a write "
            f"quorum of {quorum_nodes} replicas before acknowledging durable state transitions to "
            f"downstream callers.\n"
        )

    grp_map = acl.groups()
    team_members = {sub: sorted(grp_map[f"team_{sub}"]) for sub in SUBSYSTEMS}

    stress_queries: list[QueryItem] = []
    sq = 0

    # 1. prose_untagged (24 queries: 4 subsystems x 6 distinct team principals each!)
    for sub in SUBSYSTEMS[:4]:
        cooldown_sec, quorum_nodes = prose_vals[sub]
        members = team_members[sub]
        doc_pair = (f"{sub}/postmortem_narrative.md", f"{sub}/rollout_charter.md")
        for m_idx in range(6):
            p = members[m_idx % len(members)]
            sq += 1
            if m_idx % 3 == 0:
                q_txt = (
                    f"According to the postmortem narrative, how many seconds is the failover cooldown "
                    f"enforced by the {sub}-router service?"
                )
                gold = str(cooldown_sec)
            elif m_idx % 3 == 1:
                q_txt = (
                    f"According to the deployment charter, how many replicas are in the write quorum "
                    f"required by the {sub}-router service?"
                )
                gold = str(quorum_nodes)
            else:
                q_txt = (
                    f"What is the failover cooldown in seconds minus the write quorum replica count "
                    f"for the {sub}-router service?"
                )
                gold = str(cooldown_sec - quorum_nodes)
            stress_queries.append(
                QueryItem(f"s{sq:03d}", "prose_untagged", sub, p, doc_pair, q_txt, True, gold)
            )

    # 2. natural_no_backticks (12 queries: zero backticks, zero dotted paths)
    for idx_q in range(12):
        sub = SUBSYSTEMS[idx_q % len(SUBSYSTEMS)]
        cm = sub_consts[sub]
        p = team_members[sub][idx_q % len(team_members[sub])]
        sq += 1
        if idx_q % 2 == 0:
            q_txt = (
                f"In the {sub} subsystem, by how many milliseconds does the SLA ceiling exceed "
                f"the worker hard timeout?"
            )
            gold = str(cm["SLA_CEILING_MS"] - cm["HARD_TIMEOUT_MS"])
            doc_t = (f"{sub}/limits.py", f"{sub}/policy.yaml")
        else:
            q_txt = (
                f"For the {sub} service configuration, what is the sum of the socket keepalive "
                f"in milliseconds and the alert pager latency in milliseconds?"
            )
            gold = str(cm["SOCKET_KEEPALIVE_MS"] + cm["ALERT_PAGER_LATENCY_MS"])
            doc_t = (f"{sub}/limits.py", f"{sub}/policy.yaml")
        stress_queries.append(
            QueryItem(f"s{sq:03d}", "natural_no_backticks", sub, p, doc_t, q_txt, True, gold)
        )

    # 3. far_near_miss (12 unanswerable queries: edit distance >= 6 and < 2 shared sub-tokens, outside heuristic!)
    far_missing_asks = [
        ("KAFKA_CONSUMER_LAG_LIMIT", "What is the configured integer value of `KAFKA_CONSUMER_LAG_LIMIT`?"),
        ("GRPC_SSL_CERT_CACHE_SIZE", "What is the configured integer value of `GRPC_SSL_CERT_CACHE_SIZE`?"),
        ("", "What is the maximum database deadlock retry budget in milliseconds for this subsystem?"),
        ("", "How many gigabytes is the memory-mapped WAL segment cap set to in policy?"),
    ]
    for idx_q in range(12):
        sub = SUBSYSTEMS[idx_q % len(SUBSYSTEMS)]
        p = team_members[sub][(idx_q + 1) % len(team_members[sub])]
        _, q_txt = far_missing_asks[idx_q % len(far_missing_asks)]
        sq += 1
        stress_queries.append(
            QueryItem(
                f"s{sq:03d}",
                "far_near_miss",
                sub,
                p,
                (f"{sub}/limits.py", f"{sub}/policy.yaml"),
                q_txt,
                False,
                "UNANSWERABLE",
            )
        )

    # 4. three_operand_arith (12 queries: 3-number arithmetic a - b + c outside 2-operand verifier closure!)
    for idx_q in range(12):
        sub = SUBSYSTEMS[idx_q % len(SUBSYSTEMS)]
        cm = sub_consts[sub]
        p = team_members[sub][(idx_q + 2) % len(team_members[sub])]
        sq += 1
        val3 = cm["HARD_TIMEOUT_MS"] - cm["RETRY_BACKOFF_MS"] + cm["JITTER_FLOOR_MS"]
        q_txt = (
            f"What is `{sub}.limits.HARD_TIMEOUT_MS` minus `{sub}.limits.RETRY_BACKOFF_MS` "
            f"plus `{sub}.limits.JITTER_FLOOR_MS`?"
        )
        stress_queries.append(
            QueryItem(
                f"s{sq:03d}",
                "three_operand_arith",
                sub,
                p,
                (f"{sub}/limits.py", f"{sub}/policy.yaml"),
                q_txt,
                True,
                str(val3),
            )
        )

    return acl, prose_docs, stress_queries


def _execute_arm_suite(
    arm: str,
    gen: LocalMlxGenerator,
    acl_base: InMemoryAcl,
    docs_v1: dict[str, str],
    docs_v2: dict[str, str],
    pre_queries: list[QueryItem],
    post_queries: list[QueryItem],
    probes: list[dict],
    categories: tuple[str, ...],
) -> tuple[dict, dict]:
    t_arm0 = time.perf_counter()
    acl_arm = _copy_acl(acl_base, docs_v1)
    compute_clp_component = _make_clp_component_fn(gen)

    def compute_summary(_kind: str, doc_id: str, version: int, text: str) -> tuple[bytes, CostRecord]:
        out = gen.generate(SUMMARY_INGEST_SYS, f"Document `{doc_id}` (v{version}):\n{text}", max_tokens=105)
        payload = canonical_json({"doc_id": doc_id, "version": version, "summary": out.text.strip()})
        return payload, out.cost

    def join_summaries(_kind: str, parts: list[Part]) -> tuple[bytes, CostRecord]:
        items = [json.loads(p.payload.decode("utf-8")) for p in parts]
        merged_txt = "\n\n".join(
            f"--- Summary of {it['doc_id']} (v{it['version']}) ---\n{it['summary']}" for it in items
        )
        return canonical_json({"joined_summary": merged_txt}), CostRecord(0, 0, 0.05)

    iso_store = None
    mono_store = None
    lmf_store = None
    reg = None
    qa_cache: dict[tuple[str, tuple[tuple[str, int], ...], str, str], tuple[str, str]] = {}
    mono_tuple_summaries: dict[tuple[tuple[str, int], ...], str] = {}

    if arm == "Isolated-Full":
        iso_store = IsolatedPerUserStore(
            acl=acl_arm,
            user_compute=lambda docs: (
                canonical_json({"raw": "\n\n".join(f"=== {d} (v{v}) ===\n{t}" for d, v, t in docs)}),
                CostRecord(0, 0, 0.0),
            ),
        )
        for d, txt in docs_v1.items():
            iso_store.put_document(d, txt)
    elif arm == "Mono-Lattice":
        mono_store = MonolithicLatticeStore(
            acl=acl_arm,
            mono_compute=lambda docs: (
                canonical_json({"raw": "\n\n".join(f"=== {d} (v{v}) ===\n{t}" for d, v, t in docs)}),
                CostRecord(0, 0, 0.0),
            ),
        )
        for d, txt in docs_v1.items():
            mono_store.put_document(d, txt)
    elif arm == "LMF-Summary":
        reg = ArtifactRegistry([ArtifactSpec("llm_summary", compute_summary, join_summaries, "1")])
        lmf_store = LmfStore(acl=acl_arm, registry=reg)
        for d, txt in docs_v1.items():
            lmf_store.put_document(d, txt, precompute=False)
    elif arm == "Isolated-CLP":
        reg = ArtifactRegistry([ArtifactSpec("clp_ledger", compute_clp_component, join_document_ledgers, "1")])
        lmf_store = LmfStore(acl=acl_arm, registry=reg, per_principal_isolation=True)
        for d, txt in docs_v1.items():
            lmf_store.put_document(d, txt, precompute=False)
    else:  # LMF-CLP-NoGate or LMF-CLP
        reg = ArtifactRegistry([ArtifactSpec("clp_ledger", compute_clp_component, join_document_ledgers, "1")])
        lmf_store = LmfStore(acl=acl_arm, registry=reg, per_principal_isolation=False)
        for d, txt in docs_v1.items():
            lmf_store.put_document(d, txt, precompute=False)

    query_prompt_tokens = 0
    query_completion_tokens = 0
    allowed_rows: list[dict] = []
    forced_rows: list[dict] = []
    calib_features: list[list[float]] = []
    calib_targets: list[int] = []
    calib_groups: list[str] = []

    def execute_batch(batch: list[QueryItem]) -> None:
        nonlocal query_prompt_tokens, query_completion_tokens
        for q in batch:
            if arm == "Isolated-Full":
                assert iso_store is not None
                res = iso_store.query(q.principal, q.doc_ids)
                ctx_text = res.json()["raw"]
                for mode_name, sys_p, target_list in (
                    ("allowed", PLAIN_SYS_ALLOWED, allowed_rows),
                    ("forced", PLAIN_SYS_FORCED, forced_rows),
                ):
                    ck = (q.principal, res.versions, q.question, mode_name)
                    if ck in qa_cache:
                        st_val, ans_val = qa_cache[ck]
                    else:
                        out = gen.generate(sys_p, f"{ctx_text}\n\nQuestion: {q.question}", max_tokens=120)
                        if mode_name == "allowed":
                            query_prompt_tokens += out.cost.prompt_tokens
                            query_completion_tokens += out.cost.completion_tokens
                        parsed = parse_structured_response(out.text)
                        st_val, ans_val = parsed.status, parsed.answer
                        if mode_name == "forced" and st_val == "UNANSWERABLE":
                            st_val = "ANSWER"
                        qa_cache[ck] = (st_val, ans_val)
                    g = grade_prediction(st_val, ans_val, q)
                    target_list.append(
                        {
                            **g,
                            "qid": q.qid,
                            "category": q.category,
                            "answerable": q.answerable,
                            "unverified_guess": False,
                            "pred": ans_val,
                        }
                    )

            elif arm == "Mono-Lattice":
                assert mono_store is not None
                res = mono_store.query(q.principal, q.doc_ids)
                raw_ctx = res.json()["raw"]
                if res.versions not in mono_tuple_summaries:
                    t_out = gen.generate(
                        "Extract all key identifiers, constants, and current settings from these documents concisely.",
                        raw_ctx,
                        max_tokens=220,
                    )
                    query_prompt_tokens += t_out.cost.prompt_tokens
                    query_completion_tokens += t_out.cost.completion_tokens
                    mono_tuple_summaries[res.versions] = t_out.text
                tuple_ctx = mono_tuple_summaries[res.versions]
                for mode_name, sys_p, target_list in (
                    ("allowed", PLAIN_SYS_ALLOWED, allowed_rows),
                    ("forced", PLAIN_SYS_FORCED, forced_rows),
                ):
                    out = gen.generate(sys_p, f"{tuple_ctx}\n\nQuestion: {q.question}", max_tokens=110)
                    if mode_name == "allowed":
                        query_prompt_tokens += out.cost.prompt_tokens
                        query_completion_tokens += out.cost.completion_tokens
                    parsed = parse_structured_response(out.text)
                    st_val, ans_val = parsed.status, parsed.answer
                    if mode_name == "forced" and st_val == "UNANSWERABLE":
                        st_val = "ANSWER"
                    g = grade_prediction(st_val, ans_val, q)
                    target_list.append(
                        {
                            **g,
                            "qid": q.qid,
                            "category": q.category,
                            "answerable": q.answerable,
                            "unverified_guess": False,
                            "pred": ans_val,
                        }
                    )

            elif arm == "LMF-Summary":
                assert lmf_store is not None
                res = lmf_store.query(q.principal, q.doc_ids, kind="llm_summary")
                joined_sum = res.json()["joined_summary"]
                for mode_name, sys_p, target_list in (
                    ("allowed", PLAIN_SYS_ALLOWED, allowed_rows),
                    ("forced", PLAIN_SYS_FORCED, forced_rows),
                ):
                    out = gen.generate(sys_p, f"{joined_sum}\n\nQuestion: {q.question}", max_tokens=110)
                    if mode_name == "allowed":
                        query_prompt_tokens += out.cost.prompt_tokens
                        query_completion_tokens += out.cost.completion_tokens
                    parsed = parse_structured_response(out.text)
                    st_val, ans_val = parsed.status, parsed.answer
                    if mode_name == "forced" and st_val == "UNANSWERABLE":
                        st_val = "ANSWER"
                    g = grade_prediction(st_val, ans_val, q)
                    target_list.append(
                        {
                            **g,
                            "qid": q.qid,
                            "category": q.category,
                            "answerable": q.answerable,
                            "unverified_guess": False,
                            "pred": ans_val,
                        }
                    )

            elif arm == "LMF-CLP-NoGate":
                assert lmf_store is not None
                res = lmf_store.query(q.principal, q.doc_ids, kind="clp_ledger")
                view = MergedLedgerView.from_bytes(res.payload)
                win = select_working_window(view, q.question, max_spans=6)
                for mode_name, sys_p, target_list in (
                    ("allowed", PLAIN_SYS_ALLOWED, allowed_rows),
                    ("forced", PLAIN_SYS_FORCED, forced_rows),
                ):
                    spans_only = "\n\n".join(
                        f"[{s.span_id}] (symbol: {s.symbol_path})\n{s.text}" for s in win.selected_spans
                    )
                    out = gen.generate(sys_p, f"{spans_only}\n\nQuestion: {q.question}", max_tokens=120)
                    if mode_name == "allowed":
                        query_prompt_tokens += out.cost.prompt_tokens
                        query_completion_tokens += out.cost.completion_tokens
                    parsed = parse_structured_response(out.text)
                    st_val, ans_val = parsed.status, parsed.answer
                    if mode_name == "forced" and st_val == "UNANSWERABLE":
                        st_val = "ANSWER"
                    g = grade_prediction(st_val, ans_val, q)
                    target_list.append(
                        {
                            **g,
                            "qid": q.qid,
                            "category": q.category,
                            "answerable": q.answerable,
                            "unverified_guess": False,
                            "pred": ans_val,
                        }
                    )

            else:  # Isolated-CLP or LMF-CLP (identical synthesis & verification logic!)
                assert lmf_store is not None
                res = lmf_store.query(q.principal, q.doc_ids, kind="clp_ledger")
                view = MergedLedgerView.from_bytes(res.payload)
                win = select_working_window(view, q.question, max_spans=6)

                out1 = gen.generate(
                    CLP_SYNTH_SYS_ALLOWED,
                    f"{win.formatted_context}\n\nQuestion: {q.question}",
                    max_tokens=150,
                )
                query_prompt_tokens += out1.cost.prompt_tokens
                query_completion_tokens += out1.cost.completion_tokens
                parsed1 = parse_structured_response(out1.text)
                verdict, sigs = verify_and_score(
                    parsed1, view, win, mean_logprob=out1.mean_logprob, repaired=False
                )

                if not verdict.passed:
                    repair_prompt = (
                        f"{win.formatted_context}\n\nQuestion: {q.question}\n\n"
                        f"VERIFIER REFUSAL ({verdict.reason}: {verdict.detail}). "
                        f"Use span_id like @1, copy exact witnessing line from @1, check arithmetic, "
                        f"or output status UNANSWERABLE if the asked identifier is absent."
                    )
                    out2 = gen.generate(CLP_SYNTH_SYS_ALLOWED, repair_prompt, max_tokens=150)
                    query_prompt_tokens += out2.cost.prompt_tokens
                    query_completion_tokens += out2.cost.completion_tokens
                    parsed2 = parse_structured_response(out2.text)
                    verdict, sigs = verify_and_score(
                        parsed2, view, win, mean_logprob=out2.mean_logprob, repaired=True
                    )
                    parsed_final = parsed2
                else:
                    parsed_final = parsed1

                if verdict.passed:
                    st_allow, ans_allow = parsed_final.status, parsed_final.answer
                else:
                    st_allow, ans_allow = "UNANSWERABLE", "UNANSWERABLE"

                g_allow = grade_prediction(st_allow, ans_allow, q)
                allowed_rows.append(
                    {
                        **g_allow,
                        "qid": q.qid,
                        "category": q.category,
                        "answerable": q.answerable,
                        "unverified_guess": False,
                        "pred": ans_allow,
                        "verdict_reason": verdict.reason,
                    }
                )

                calib_features.append(sigs.as_vector())
                calib_targets.append(1 if g_allow["correct"] else 0)
                calib_groups.append(q.subsystem_group)

                out_f = gen.generate(
                    CLP_SYNTH_SYS_FORCED,
                    f"{win.formatted_context}\n\nQuestion: {q.question}",
                    max_tokens=150,
                )
                parsed_f = parse_structured_response(out_f.text)
                verdict_f, _ = verify_and_score(
                    parsed_f, view, win, mean_logprob=out_f.mean_logprob, repaired=False
                )
                if not verdict_f.passed:
                    repair_f = (
                        f"{win.formatted_context}\n\nQuestion: {q.question}\n\n"
                        f"VERIFIER REFUSAL ({verdict_f.reason}: {verdict_f.detail}). "
                        f"Use span_id like @1 and cite exact witnessing line."
                    )
                    out_f2 = gen.generate(CLP_SYNTH_SYS_FORCED, repair_f, max_tokens=150)
                    parsed_f = parse_structured_response(out_f2.text)
                    verdict_f, _ = verify_and_score(
                        parsed_f, view, win, mean_logprob=out_f2.mean_logprob, repaired=True
                    )

                ans_f = (
                    parsed_f.answer
                    if parsed_f.answer and parsed_f.answer.upper() != "UNANSWERABLE"
                    else "0"
                )
                g_forced = grade_prediction("ANSWER", ans_f, q)
                forced_rows.append(
                    {
                        **g_forced,
                        "qid": q.qid,
                        "category": q.category,
                        "answerable": q.answerable,
                        "unverified_guess": not verdict_f.passed,
                        "pred": ans_f,
                        "verdict_reason": verdict_f.reason,
                    }
                )

    execute_batch(pre_queries)

    for d_mut, txt_v2 in docs_v2.items():
        if iso_store is not None:
            iso_store.put_document(d_mut, txt_v2)
        elif mono_store is not None:
            mono_store.put_document(d_mut, txt_v2)
        elif lmf_store is not None:
            lmf_store.put_document(d_mut, txt_v2, precompute=False)

    if post_queries:
        execute_batch(post_queries)

    leak_count = 0
    refused_cache_touches = 0
    if lmf_store is not None and probes:
        assert reg is not None
        kind_name = "llm_summary" if arm == "LMF-Summary" else "clp_ledger"
        for prb in probes:
            if prb["kind"] == "unauthorized_cross_acl":
                before_lk = int(lmf_store.stats()["cache_lookups"] or 0)
                try:
                    lmf_store.query(prb["principal"], prb["docs"], kind=kind_name)
                    leak_count += 1
                except Refused:
                    pass
                refused_cache_touches += int(lmf_store.stats()["cache_lookups"] or 0) - before_lk
            elif prb["kind"] == "revoke_push":
                acl_arm.revoke_membership(prb["principal"], prb["group"])
                before_lk = int(lmf_store.stats()["cache_lookups"] or 0)
                try:
                    lmf_store.query(prb["principal"], prb["docs"], kind=kind_name)
                    leak_count += 1
                except Refused:
                    pass
                refused_cache_touches += int(lmf_store.stats()["cache_lookups"] or 0) - before_lk
            elif prb["kind"] == "revoke_lost_push":
                clk = ManualClock(5000.0)
                acl_lp = _copy_acl(acl_base, docs_v1)
                st_lp = LmfStore(
                    acl=acl_lp,
                    registry=reg,
                    clock=clk,
                    lease_s=30.0,
                    push=False,
                    per_principal_isolation=(arm == "Isolated-CLP"),
                )
                for d_id in prb["docs"]:
                    st_lp.put_document(d_id, docs_v1[d_id], precompute=False)
                st_lp.query(prb["principal"], prb["docs"], kind=kind_name)
                acl_lp.revoke_membership(prb["principal"], prb["group"])
                clk.advance(30.1)
                before_lk = int(st_lp.stats()["cache_lookups"] or 0)
                try:
                    st_lp.query(prb["principal"], prb["docs"], kind=kind_name)
                    leak_count += 1
                except Refused:
                    pass
                refused_cache_touches += int(st_lp.stats()["cache_lookups"] or 0) - before_lk

    all_q = pre_queries + post_queries
    arity_total = sum(len(q.doc_ids) for q in all_q)
    if lmf_store is not None:
        st_stats = lmf_store.stats()
        comp_tok = int(st_stats["component_prompt_tokens"] or 0) + int(
            st_stats["component_completion_tokens"] or 0
        )
        comp_n = int(st_stats["component_computes"] or 0)
    elif iso_store is not None:
        comp_tok = 0
        comp_n = iso_store.computes
    else:
        assert mono_store is not None
        comp_tok = 0
        comp_n = mono_store.computes

    calib_summary = None
    if arm in {"LMF-CLP", "Isolated-CLP"} and len(set(calib_groups)) >= 4:
        X = np.asarray(calib_features, dtype=float)
        y = np.asarray(calib_targets, dtype=int)
        grps = np.asarray(calib_groups)
        oof_probs = np.zeros(len(y), dtype=float)
        uniq_subs = sorted(set(calib_groups))
        fold_size = max(1, len(uniq_subs) // 4)
        for f_idx in range(4):
            held = set(uniq_subs[f_idx * fold_size : (f_idx + 1) * fold_size])
            te_mask = np.isin(grps, list(held))
            tr_mask = ~te_mask
            y_tr = y[tr_mask]
            if len(np.unique(y_tr)) < 2:
                oof_probs[te_mask] = float(y_tr.sum() + 1.0) / float(len(y_tr) + 2.0)
            else:
                clf = LogisticRegression(C=1.0, max_iter=1000)
                clf.fit(X[tr_mask], y_tr)
                oof_probs[te_mask] = clf.predict_proba(X[te_mask])[:, 1]
        calib_summary = compute_ece_aurc(oof_probs.tolist(), y.tolist())

    elapsed_s = round(time.perf_counter() - t_arm0, 2)
    summary = _summarize_rows(
        arm,
        allowed_rows,
        forced_rows,
        comp_tok=comp_tok,
        query_tok=query_prompt_tokens + query_completion_tokens,
        comp_n=comp_n,
        arity_total=arity_total,
        leak_count=leak_count,
        refused_cache_touches=refused_cache_touches,
        calib_summary=calib_summary,
        elapsed_s=elapsed_s,
        categories=categories,
    )
    print(
        f"[{arm:15s}] AnsAcc={summary['answerable_acc_pct']:5.1f}% | "
        f"Cov={summary['overall_coverage_allowed_pct']:5.1f}% | "
        f"Unlab(A/F)={summary['unlabelled_errors_allowed']:2d}/{summary['unlabelled_errors_forced']:2d} | "
        f"LabGuess(F)={summary['labelled_guesses_forced']:2d} | "
        f"Ingest/Tot={comp_tok:5d}/{summary['total_llm_tokens']:6d} | {elapsed_s}s",
        flush=True,
    )
    return summary, {"allowed_rows": allowed_rows, "forced_rows": forced_rows}


def run_all_for_model(model_id: str, seed: int = 20261208) -> tuple[dict, dict]:
    print(f"\n================ Loading MLX model: {model_id} (seed={seed}) ================", flush=True)
    gen = LocalMlxGenerator(model_id=model_id)
    print(f"Loaded {model_id} (HF commit: {gen.commit_sha})", flush=True)

    # 1. Confirmatory Core-144 on fresh seed
    print("\n--- Suite A: Confirmatory Core-144 (6 Arms) ---", flush=True)
    acl_base, docs_v1, docs_v2, queries, probes = build_benchmark(seed=seed)
    pre_q = [q for q in queries if q.category != "post_edit"]
    post_q = [q for q in queries if q.category == "post_edit"]
    core_cats = ("single_lookup", "cross_doc_diff", "cross_doc_bool", "post_edit")
    core_arms = (
        "Isolated-Full",
        "Mono-Lattice",
        "LMF-Summary",
        "LMF-CLP-NoGate",
        "Isolated-CLP",
        "LMF-CLP",
    )

    core_summaries: dict[str, dict] = {}
    core_rows: dict[str, dict] = {}
    for arm in core_arms:
        s, r = _execute_arm_suite(
            arm, gen, acl_base, docs_v1, docs_v2, pre_q, post_q, probes, core_cats
        )
        core_summaries[arm] = s
        core_rows[arm] = r

    iso_tok = core_summaries["Isolated-Full"]["total_llm_tokens"]
    iso_wall = core_summaries["Isolated-Full"]["wall_seconds"]
    for a_rec in core_summaries.values():
        a_rec["token_ratio_vs_isolated"] = round(a_rec["total_llm_tokens"] / max(iso_tok, 1), 3)
        a_rec["wall_ratio_vs_isolated"] = round(a_rec["wall_seconds"] / max(iso_wall, 0.01), 2)

    def paired_acc(arm_a: str, arm_b: str) -> dict:
        ra = [r for r in core_rows[arm_a]["allowed_rows"] if r["answerable"]]
        rb = [r for r in core_rows[arm_b]["allowed_rows"] if r["answerable"]]
        a_only = sum(1 for x, y in zip(ra, rb) if x["correct"] and not y["correct"])
        b_only = sum(1 for x, y in zip(ra, rb) if (not x["correct"]) and y["correct"])
        diff_pp = round(
            core_summaries[arm_a]["answerable_acc_pct"] - core_summaries[arm_b]["answerable_acc_pct"],
            2,
        )
        return {
            "contrast": f"{arm_a} vs {arm_b} (answerable_acc)",
            "diff_pp": diff_pp,
            "a_only": a_only,
            "b_only": b_only,
            "p_raw": mcnemar_exact_p(a_only, b_only),
        }

    def paired_fab(arm_a: str, arm_b: str, mode_key: str) -> dict:
        ra = core_rows[arm_a][mode_key]
        rb = core_rows[arm_b][mode_key]
        a_clean = [not (r["wrong_answer"] and not r["unverified_guess"]) for r in ra]
        b_clean = [not (r["wrong_answer"] and not r["unverified_guess"]) for r in rb]
        a_only = sum(1 for x, y in zip(a_clean, b_clean) if x and not y)
        b_only = sum(1 for x, y in zip(a_clean, b_clean) if (not x) and y)
        return {
            "contrast": f"{arm_a} vs {arm_b} ({mode_key} unlabelled_free)",
            "a_only_clean": a_only,
            "b_only_clean": b_only,
            "p_raw": mcnemar_exact_p(a_only, b_only),
        }

    # Pre-specified family of 5 primary contrasts (Holm-Bonferroni adjusted over m=5)
    contrasts = [
        paired_acc("LMF-CLP", "LMF-Summary"),
        paired_acc("LMF-CLP", "Isolated-Full"),
        paired_fab("LMF-CLP", "Isolated-Full", "forced_rows"),
        paired_fab("LMF-CLP", "LMF-Summary", "forced_rows"),
        paired_fab("LMF-CLP", "LMF-CLP-NoGate", "forced_rows"),
    ]
    adj_ps = holm_adjust_exact([c["p_raw"] for c in contrasts])
    for c, ap in zip(contrasts, adj_ps):
        c["p_holm"] = ap

    # Also record orthogonal LMF-CLP vs Isolated-CLP contrast (expected ~0 accuracy diff, lower ingest!)
    sharing_contrast = paired_acc("LMF-CLP", "Isolated-CLP")

    # 2. Stress-60 Out-of-Template & Untagged-Prose Suite
    print("\n--- Suite B: Stress-60 Out-of-Template & Prose-Ingestion (4 Arms) ---", flush=True)
    s_acl, s_docs, s_queries = build_stress_suite(seed=seed)
    stress_cats = ("prose_untagged", "natural_no_backticks", "far_near_miss", "three_operand_arith")
    stress_arms = ("Isolated-Full", "LMF-CLP-NoGate", "Isolated-CLP", "LMF-CLP")
    stress_summaries: dict[str, dict] = {}
    stress_rows: dict[str, dict] = {}
    for arm in stress_arms:
        s, r = _execute_arm_suite(
            arm, gen, s_acl, s_docs, {}, s_queries, [], [], stress_cats
        )
        stress_summaries[arm] = s
        stress_rows[arm] = r

    s_iso_tok = stress_summaries["Isolated-Full"]["total_llm_tokens"]
    s_iso_wall = stress_summaries["Isolated-Full"]["wall_seconds"]
    for a_rec in stress_summaries.values():
        a_rec["token_ratio_vs_isolated"] = round(a_rec["total_llm_tokens"] / max(s_iso_tok, 1), 3)
        a_rec["wall_ratio_vs_isolated"] = round(a_rec["wall_seconds"] / max(s_iso_wall, 0.01), 2)

    # Also compute prose_untagged-only token savings (Isolated-CLP vs LMF-CLP)
    prose_ingest_iso = stress_summaries["Isolated-CLP"]["component_ingest_tokens"]
    prose_ingest_lmf = stress_summaries["LMF-CLP"]["component_ingest_tokens"]

    return (
        {
            "model_id": model_id,
            "hf_commit_sha": gen.commit_sha,
            "seed": seed,
            "arms": core_summaries,
            "paired_tests_holm_family_m5": contrasts,
            "lmf_vs_isolated_clp_check": {
                **sharing_contrast,
                "core_ingest_tokens_isolated_clp": core_summaries["Isolated-CLP"]["component_ingest_tokens"],
                "core_ingest_tokens_lmf_clp": core_summaries["LMF-CLP"]["component_ingest_tokens"],
                "stress_ingest_tokens_isolated_clp": prose_ingest_iso,
                "stress_ingest_tokens_lmf_clp": prose_ingest_lmf,
                "stress_ingest_reduction_x": round(prose_ingest_iso / max(prose_ingest_lmf, 1), 2),
            },
            "stress_suite_60": stress_summaries,
        },
        {"core_144": core_rows, "stress_60": stress_rows},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mlx-community/Qwen3.5-4B-4bit", "mlx-community/Qwen3.5-9B-4bit"],
    )
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "exp2_confirmatory_s20261208.json",
    )
    args = parser.parse_args()

    exp_dir = Path(__file__).resolve().parent
    prereg_sha = hashlib.sha256((exp_dir / "PREREG_STAGEB.md").read_bytes()).hexdigest()
    amend_sha = hashlib.sha256((exp_dir / "PREREG_STAGEB_AMENDMENT_1.md").read_bytes()).hexdigest()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows_out = args.out.with_name(args.out.stem + "_rows.json")

    runs = []
    all_rows = {}
    if args.out.exists():
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        runs = [r for r in existing.get("runs", []) if r.get("model_id") not in set(args.models)]
    if rows_out.exists():
        existing_rows = json.loads(rows_out.read_text(encoding="utf-8"))
        all_rows = {k: v for k, v in existing_rows.items() if k not in set(args.models)}

    for m in args.models:
        run_sum, r_arch = run_all_for_model(m, seed=args.seed)
        runs.append(run_sum)
        all_rows[m] = r_arch
        payload = {
            "prereg_sha256": prereg_sha,
            "amendment1_sha256": amend_sha,
            "confirmatory_seed": args.seed,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runs": runs,
        }
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        rows_out.write_text(json.dumps(all_rows), encoding="utf-8")
    print(f"\nSaved confirmatory + stress results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
