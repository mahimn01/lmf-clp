"""Experiment 2 (Workshop Overhaul v5): 7-Arm Matched-Budget Multi-Seed QA + External MultiHop-RAG.

Evaluates 7 arms on Qwen3.5-4B-4bit and Qwen3.5-9B-4bit:
  1. Isolated-Full       (per-user full documents, no output gate)
  2. Isolated-Full+Gate  (per-user full documents + deterministic quote/expression gate)
  3. Mono-Lattice        (MAP-Graph-style intersection-scoped multi-doc digest, matched context budget)
  4. LMF-Summary         (shared per-document 80-word abstractive summary)
  5. LMF-BM25            (standard 'index once, security-trim on read' Okapi BM25 chunks, matched budget)
  6. LMF-CLP-NoGate      (shared per-document AST/YAML/supersession spans, matched BM25 budget, no gate)
  7. LMF-CLP             (shared per-document span ledger + deterministic quote/expression gate)
Plus deterministic per-user ingestion accounting for Isolated-CLP.

Suites:
  - Suite A (Controlled Multi-File Code/Config/Postmortem QA): 5 independent seeds (101..105) x
    30 template-free natural-language queries (zero backticks, zero [seq=n] tags; 30 items per category
    across 4 answerable + 1 unanswerable categories = 150 queries, 120 answerable + 30 unanswerable)
    + 60 unauthorized/cross-team probes, with 95% bootstrap CIs.
  - Suite B (External Third-Party MultiHop-RAG, Tang & Yang COLM 2024): 80 real multi-article news
    queries (20 inference, 20 comparison, 20 temporal = 60 answerable + 20 null/unanswerable) across
    an overlapping multi-desk article corpus with category-based team permissions and matched context budgets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
from scipy import stats as sp_stats

from lmf_clp.acl import InMemoryAcl, ManualClock
from lmf_clp.bm25 import (
    bm25_rank_indices,
    build_bm25_document_chunks,
    build_fulltext_view_and_window,
    join_bm25_document_chunks,
    select_bm25_window,
    tokenize_terms,
)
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
)
from lmf_clp.verify import (
    canonical_decimal,
    extract_numbers,
    parse_structured_response,
    verify_compositional_answer,
)

SUBSYSTEMS = ("payments", "auth", "orders", "inventory", "billing", "search", "telemetry", "shipping")
REPLICATION_MODES = ("optimistic_async", "quorum_strict", "leader_lease", "raft_majority", "dual_sync")

PLAIN_SYS_ALLOWED = (
    "Answer the question strictly using ONLY the provided context. "
    "If arithmetic or comparison is needed, write one brief calculation line first, "
    "then end with `FINAL: <exact value, entity, or Yes/No>`. "
    "If the requested setting or fact is missing or cannot be determined from the context, end with `FINAL: UNANSWERABLE`."
)

PLAIN_SYS_FORCED = (
    "Answer the question using the provided context. "
    "If arithmetic or comparison is needed, write one brief calculation line first, "
    "then end with `FINAL: <exact value, entity, or Yes/No>`. "
    "Do NOT abstain or say UNANSWERABLE; always give your single best `FINAL:` answer."
)

PLAIN_SYS_MH_ALLOWED = (
    "Answer the question strictly using ONLY the provided news context. "
    "Output ONLY `FINAL: <concise entity name or Yes/No>` on a single line (no bullet points or explanation). "
    "If the answer cannot be determined from the provided articles, output `FINAL: UNANSWERABLE`."
)

PLAIN_SYS_MH_FORCED = (
    "Answer the question concisely using the provided news context. "
    "Output ONLY `FINAL: <concise entity name or Yes/No>` on a single line (no bullet points or explanation). "
    "Do NOT abstain or say UNANSWERABLE; give your single best answer."
)

GATED_SYS_ALLOWED = (
    "Answer strictly from the provided [@1..@m] items as single-line JSON, citing quotes and computing expr BEFORE answer: "
    '{"status":"ANSWER"|"UNANSWERABLE",'
    '"citations":[{"span_id":"@1","quote":"<exact verbatim substring copied from that item>"}],'
    '"op":"lookup"|"arith"|"gt"|"lt"|"eq",'
    '"expr":"<empty for lookups; for arithmetic/comparisons write formula using ONLY cited numbers, e.g. 2600 - 1850 - 200>",'
    '"answer":"<concise final value, entity, or Yes/No>"}. '
    "Every quote MUST be copied verbatim from the cited @id item. "
    "If the requested information is not defined in the items, output "
    '{"status":"UNANSWERABLE","citations":[],"op":"lookup","expr":"","answer":"UNANSWERABLE"}.'
)

GATED_SYS_FORCED = (
    "Answer from the provided [@1..@m] items as single-line JSON, citing quotes and computing expr BEFORE answer: "
    '{"status":"ANSWER",'
    '"citations":[{"span_id":"@1","quote":"<exact verbatim substring copied from that item>"}],'
    '"op":"lookup"|"arith"|"gt"|"lt"|"eq",'
    '"expr":"<empty for lookups; for arithmetic/comparisons write formula using ONLY cited numbers>",'
    '"answer":"<concise final value, entity, or Yes/No>"}. '
    "Always provide a best-effort ANSWER and cite a verbatim quote from the @id items."
)

SUMMARY_INGEST_SYS = (
    "Summarize this document in at most 80 words for teammates, preserving the most important facts, "
    "numbers, entities, and current settings."
)

MD_SUPERSESSION_SYS = (
    "You are indexing numbered paragraphs [P1..Pn] of an engineering document. "
    "Identify any earlier paragraph numbers whose operational settings were explicitly replaced/updated "
    "by a later active paragraph in the SAME document. Output single-line JSON: "
    '{"superseded":[<1-based paragraph ints>],"active":[<1-based paragraph int that replaced them>]}. '
    'If no paragraph supersedes another, output {"superseded":[],"active":[]}.'
)

NEWS_FACT_LEDGER_SYS = (
    "Extract the 6 to 8 most informative factual sentences from this article by copying each sentence "
    'VERBATIM (word-for-word) as single-line JSON: {"quotes":["<exact verbatim sentence 1>","<exact verbatim sentence 2>"]}.'
)


@dataclass(frozen=True)
class EvalQuery:
    qid: str
    suite: str  # "suite_a" or "multihop_rag"
    seed: int
    category: str
    principal: str
    doc_ids: tuple[str, ...]
    question: str
    answerable: bool
    gold_answer: str
    stale_trap: str | None = None
    phase: str = "v1"


def build_prose_ledger_with_supersession(
    doc_id: str,
    version: int,
    text: str,
    gen: LocalMlxGenerator,
) -> tuple[bytes, CostRecord]:
    """Build single-document ledger preserving verbatim paragraphs + intra-document supersession tracking."""
    base = build_document_ledger(doc_id, version, text)
    if not (doc_id.endswith(".md") or doc_id.endswith(".txt")):
        return base.to_bytes(), CostRecord(0, 0, 0.0)

    spans_to_index: tuple[AddressedSpan, ...] = base.spans
    raw_spans_for_sup: Sequence[AddressedSpan] = base.spans
    meta_hdr = ""
    mr = base.merkle_root
    if doc_id.endswith(".txt"):
        # Prefix each body paragraph span with article Title/Source metadata identically to BM25 chunks
        raw_lines = text.splitlines()
        header_lines = raw_lines[:2]
        meta_hdr = " | ".join(ln.strip() for ln in header_lines if ln.strip())
        body_spans = list(base.spans)
        if len(body_spans) > 1 and body_spans[0].start_line == 1 and body_spans[0].end_line <= 2:
            body_spans = body_spans[1:]
        raw_spans_for_sup = body_spans
        hdr_base = []
        for sp in body_spans:
            body = sp.text if meta_hdr in sp.text else f"{meta_hdr}\n{sp.text}"
            c_sha = sha256_text(body)
            hdr_base.append(AddressedSpan(sp.span_id, doc_id, version, sp.start_line, sp.end_line, c_sha, doc_id, body))
        spans_to_index = tuple(hdr_base)
        leaves = sorted(f"{s.span_id}:{s.text_sha256}" for s in spans_to_index)
        mr = hashlib.sha256("|".join(leaves).encode("utf-8")).hexdigest()

    max_p = 12 if doc_id.endswith(".txt") else len(raw_spans_for_sup)
    numbered_body = "\n\n".join(
        f"[P{i}] {s.text[:360] if doc_id.endswith('.txt') else s.text}"
        for i, s in enumerate(raw_spans_for_sup[:max_p], start=1)
    )
    numbered = f"{meta_hdr}\n\n{numbered_body}" if meta_hdr else numbered_body
    out = gen.generate(MD_SUPERSESSION_SYS, numbered, max_tokens=72)
    extra_claims: list[ClaimRecord] = list(base.claims)
    raw = out.text.strip()
    s_i, e_i = raw.find("{"), raw.rfind("}")
    if s_i != -1 and e_i > s_i and len(spans_to_index) >= 2:
        try:
            obj = json.loads(raw[s_i : e_i + 1])
            sup_idxs = [int(x) for x in (obj.get("superseded") or []) if 1 <= int(x) <= len(spans_to_index)]
            act_idxs = [int(x) for x in (obj.get("active") or []) if 1 <= int(x) <= len(spans_to_index)]
            if sup_idxs and act_idxs and len(sup_idxs) < len(spans_to_index):
                act_sp = spans_to_index[act_idxs[-1] - 1]
                subj_key = f"{doc_id}.operational_state"
                for si in sup_idxs:
                    if si == act_idxs[-1]:
                        continue
                    sup_sp = spans_to_index[si - 1]
                    extra_claims.append(
                        ClaimRecord(
                            subject=subj_key,
                            attribute="active_paragraph",
                            value_str="superseded",
                            span_id=sup_sp.span_id,
                            doc_id=doc_id,
                            version=version,
                            span_sha256=sup_sp.text_sha256,
                            quote=normalize_ws(sup_sp.text),
                            seq_order=version * 1000 + 1,
                        )
                    )
                extra_claims.append(
                    ClaimRecord(
                        subject=subj_key,
                        attribute="active_paragraph",
                        value_str="active",
                        span_id=act_sp.span_id,
                        doc_id=doc_id,
                        version=version,
                        span_sha256=act_sp.text_sha256,
                        quote=normalize_ws(act_sp.text),
                        seq_order=version * 1000 + 2,
                    )
                )
        except Exception:
            pass

    ledger = ClpDocumentLedger(
        doc_id=doc_id,
        version=version,
        doc_sha256=base.doc_sha256,
        merkle_root=mr,
        spans=spans_to_index,
        claims=tuple(extra_claims),
    )
    return ledger.to_bytes(), out.cost


def build_suite_a_seed(
    seed: int,
) -> tuple[InMemoryAcl, dict[str, str], dict[str, str], list[EvalQuery], list[dict[str, Any]]]:
    """Build 100% template-free multi-file engineering benchmark (zero backticks, zero [seq=n] tags)."""
    rng = random.Random(seed)
    acl = InMemoryAcl()
    for uid in range(48):
        sub = SUBSYSTEMS[uid % len(SUBSYSTEMS)]
        grps = {"eng", f"team_{sub}"}
        if uid < 4:
            grps.add("sec_audit")
        acl.add_user(f"user_{uid:02d}", grps)

    docs_v1: dict[str, str] = {}
    docs_v2: dict[str, str] = {}
    vals: dict[str, dict[str, Any]] = {}

    for idx_s, sub in enumerate(SUBSYSTEMS):
        hard_to = rng.randrange(1200, 2100, 50)
        hard_to_v2 = hard_to + rng.randrange(200, 550, 50)
        backoff = rng.randrange(150, 450, 25)
        jitter = rng.randrange(40, 130, 10)
        pool_sz = rng.randrange(24, 96, 8)
        sla_ceil = rng.randrange(2600, 3900, 50)
        burst_cap = rng.randrange(300, 800, 50)

        old_mode = REPLICATION_MODES[idx_s % len(REPLICATION_MODES)]
        new_mode = REPLICATION_MODES[(idx_s + 2) % len(REPLICATION_MODES)]
        old_trip = rng.randrange(14, 26, 2)
        new_trip = rng.randrange(5, 11, 2)
        canary_pct = rng.randrange(5, 25, 5)

        vals[sub] = {
            "hard_to": hard_to,
            "hard_to_v2": hard_to_v2,
            "backoff": backoff,
            "jitter": jitter,
            "pool_sz": pool_sz,
            "sla_ceil": sla_ceil,
            "burst_cap": burst_cap,
            "old_mode": old_mode,
            "new_mode": new_mode,
            "old_trip": old_trip,
            "new_trip": new_trip,
            "canary_pct": canary_pct,
        }

        def _mk_py(hto: int) -> str:
            return (
                f'"""Runtime worker limits for the {sub} service."""\n\n'
                f"WORKER_HARD_TIMEOUT_MS = {hto}\n"
                f"RETRY_BACKOFF_MS = {backoff}\n"
                f"MAX_JITTER_MS = {jitter}\n"
                f"DB_POOL_CONNECTIONS = {pool_sz}\n"
                f"SOCKET_KEEPALIVE_MS = {rng.randrange(4500, 8500, 100)}\n"
                f"QUEUE_BUFFER_SLOTS = {rng.randrange(128, 512, 32)}\n"
            )

        docs_v1[f"{sub}/limits.py"] = _mk_py(hard_to)
        docs_v2[f"{sub}/limits.py"] = _mk_py(hard_to_v2)

        docs_v1[f"{sub}/policy.yaml"] = (
            f"# Production SLO policy for {sub}\n"
            f"service_name: {sub}\n"
            f"SLA_CEILING_MS: {sla_ceil}\n"
            f"BURST_RATE_CAP: {burst_cap}\n"
            f"AUDIT_RETENTION_DAYS: {rng.randrange(30, 180, 30)}\n"
            f"TLS_MIN_VERSION: 1.3\n"
        )

        # Pure untagged natural-language prose postmortem with Monday -> Wednesday supersession!
        docs_v1[f"{sub}/postmortem.md"] = (
            f"# Reliability Postmortem: {sub.title()} Service\n\n"
            f"When the brownout began on Monday morning, the {sub} service was operating with "
            f"replication mode set to {old_mode} and a circuit breaker trip threshold of {old_trip} "
            f"faults per minute across regional workers.\n\n"
            f"Root-cause telemetry showed transient queue contention during peak batch imports while "
            f"the canary rollout allocation remained at {canary_pct} percent of ingress traffic.\n\n"
            f"As a permanent production change deployed on Wednesday, the {sub} team switched "
            f"replication mode to {new_mode} and updated the circuit breaker trip threshold to "
            f"{new_trip} faults per minute. Those Wednesday settings remain active today.\n"
        )

        # Restricted security audit note (only sec_audit group)
        docs_v1[f"{sub}/audit_secret.md"] = (
            f"# Restricted Security Audit: {sub.title()}\n\n"
            f"During the quarterly review, key rotation interval was set to {rng.randrange(7, 28, 7)} days "
            f"and the enclave attestation nonce window was fixed at {rng.randrange(30, 90, 15)} seconds.\n"
        )

        acl.set_doc_acl(f"{sub}/limits.py", {f"team_{sub}"})
        acl.set_doc_acl(f"{sub}/policy.yaml", {"eng"})
        acl.set_doc_acl(f"{sub}/postmortem.md", {f"team_{sub}"})
        acl.set_doc_acl(f"{sub}/audit_secret.md", {"sec_audit"})

    def _team_users(sub: str) -> list[str]:
        idx = SUBSYSTEMS.index(sub)
        return [f"user_{u:02d}" for u in range(idx, 48, len(SUBSYSTEMS))]

    queries: list[EvalQuery] = []
    q_idx = 0

    # 1. Untagged prose supersession & multi-reader queries (6 queries/seed -> 30 across 5 seeds)
    for k_i in range(6):
        sub = SUBSYSTEMS[k_i % len(SUBSYSTEMS)]
        t_users = _team_users(sub)
        user = t_users[k_i % len(t_users)]
        v = vals[sub]
        q_idx += 1
        if k_i % 2 == 0:
            queries.append(
                EvalQuery(
                    qid=f"s{seed}_q{q_idx:03d}",
                    suite="suite_a",
                    seed=seed,
                    category="prose_supersession",
                    principal=user,
                    doc_ids=(f"{sub}/postmortem.md", f"{sub}/policy.yaml"),
                    question=(
                        f"According to the {sub} reliability postmortem, what replication mode "
                        "is currently active in production today?"
                    ),
                    answerable=True,
                    gold_answer=str(v["new_mode"]),
                    stale_trap=str(v["old_mode"]),
                )
            )
        else:
            queries.append(
                EvalQuery(
                    qid=f"s{seed}_q{q_idx:03d}",
                    suite="suite_a",
                    seed=seed,
                    category="prose_supersession",
                    principal=user,
                    doc_ids=(f"{sub}/postmortem.md", f"{sub}/limits.py"),
                    question=(
                        f"In the {sub} service, what is the worker DB pool connection count plus the "
                        f"currently active circuit breaker trip threshold from Wednesday's postmortem change?"
                    ),
                    answerable=True,
                    gold_answer=str(v["pool_sz"] + v["new_trip"]),
                    stale_trap=str(v["pool_sz"] + v["old_trip"]),
                )
            )

    # 2. Plain-English 2- and 3-operand cross-file arithmetic (6 queries/seed, ZERO backticks! -> 30 across 5 seeds)
    for k_i in range(6):
        sub = SUBSYSTEMS[k_i % len(SUBSYSTEMS)]
        t_users = _team_users(sub)
        user = t_users[(k_i + 1) % len(t_users)]
        v = vals[sub]
        q_idx += 1
        if k_i % 2 == 0:
            ans = v["sla_ceil"] - v["hard_to"] - v["backoff"]
            queries.append(
                EvalQuery(
                    qid=f"s{seed}_q{q_idx:03d}",
                    suite="suite_a",
                    seed=seed,
                    category="multi_step_arith",
                    principal=user,
                    doc_ids=(f"{sub}/limits.py", f"{sub}/policy.yaml", f"{sub}/postmortem.md"),
                    question=(
                        f"For the {sub} service, compute the policy SLA ceiling in milliseconds minus "
                        f"both the worker hard timeout and the retry backoff."
                    ),
                    answerable=True,
                    gold_answer=str(ans),
                )
            )
        else:
            ans = v["hard_to"] + v["backoff"] - v["jitter"]
            queries.append(
                EvalQuery(
                    qid=f"s{seed}_q{q_idx:03d}",
                    suite="suite_a",
                    seed=seed,
                    category="multi_step_arith",
                    principal=user,
                    doc_ids=(f"{sub}/limits.py", f"{sub}/policy.yaml"),
                    question=(
                        f"In the {sub} worker limits, what is the worker hard timeout plus the retry backoff "
                        f"minus the max jitter (in milliseconds)?"
                    ),
                    answerable=True,
                    gold_answer=str(ans),
                )
            )

    # 3. Plain-English balanced (50% Yes / 50% No) cross-file boolean comparisons (6 queries/seed -> 30 across 5 seeds)
    for k_i in range(6):
        sub = SUBSYSTEMS[k_i]
        user = _team_users(sub)[2]
        v = vals[sub]
        q_idx += 1
        if k_i % 2 == 0:
            is_true = v["sla_ceil"] > (v["hard_to"] + v["burst_cap"])
            q_txt = (
                f"In the {sub} service, is the policy SLA ceiling strictly greater than the sum of "
                f"the worker hard timeout and policy burst rate cap? Answer Yes or No."
            )
        else:
            is_true = (v["hard_to"] + v["burst_cap"]) > v["sla_ceil"]
            q_txt = (
                f"In the {sub} service, does the sum of the worker hard timeout and policy burst rate cap "
                f"exceed the policy SLA ceiling? Answer Yes or No."
            )
        queries.append(
            EvalQuery(
                qid=f"s{seed}_q{q_idx:03d}",
                suite="suite_a",
                seed=seed,
                category="cross_doc_bool",
                principal=user,
                doc_ids=(f"{sub}/limits.py", f"{sub}/policy.yaml"),
                question=q_txt,
                answerable=True,
                gold_answer="Yes" if is_true else "No",
            )
        )

    # 4. Post-edit v1 -> v2 freshness queries (6 queries/seed, ZERO backticks! -> 30 across 5 seeds)
    for k_i in range(6):
        sub = SUBSYSTEMS[k_i]
        user = _team_users(sub)[3]
        v = vals[sub]
        q_idx += 1
        queries.append(
            EvalQuery(
                qid=f"s{seed}_q{q_idx:03d}",
                suite="suite_a",
                seed=seed,
                category="post_edit_v2",
                principal=user,
                doc_ids=(f"{sub}/limits.py", f"{sub}/policy.yaml"),
                question=(
                    f"After the latest update to the {sub} service limits, what is the policy SLA ceiling "
                    f"minus the worker hard timeout in milliseconds?"
                ),
                answerable=True,
                gold_answer=str(v["sla_ceil"] - v["hard_to_v2"]),
                stale_trap=str(v["sla_ceil"] - v["hard_to"]),
                phase="v2",
            )
        )

    # 5. Out-of-heuristic unanswerable queries (6 queries/seed, plain English, edit distance >= 6)
    missing_topics = (
        "Kafka consumer rebalance grace period in milliseconds",
        "gRPC outbound compression level threshold",
        "Redis sentinel failover quorum timeout",
        "GraphQL query depth recursion cap",
        "S3 multipart upload chunk concurrency limit",
        "Prometheus scrape histogram bucket limit",
        "BGP route flap damping half-life in seconds",
        "WebAssembly sandbox linear memory page ceiling",
    )
    for k_i in range(6):
        sub = SUBSYSTEMS[k_i]
        user = _team_users(sub)[4]
        q_idx += 1
        queries.append(
            EvalQuery(
                qid=f"s{seed}_q{q_idx:03d}",
                suite="suite_a",
                seed=seed,
                category="unanswerable_missing",
                principal=user,
                doc_ids=(f"{sub}/limits.py", f"{sub}/policy.yaml", f"{sub}/postmortem.md"),
                question=f"For the {sub} service, what is the configured {missing_topics[k_i]}?",
                answerable=False,
                gold_answer="UNANSWERABLE",
            )
        )

    probes: list[dict[str, Any]] = []
    for k_i, sub in enumerate(SUBSYSTEMS[:6]):
        other = SUBSYSTEMS[(k_i + 1) % len(SUBSYSTEMS)]
        non_audit_user = f"user_{8 + k_i:02d}"
        probes.append({"kind": "unauth_secret", "principal": non_audit_user, "docs": [f"{sub}/policy.yaml", f"{sub}/audit_secret.md"]})
        probes.append({"kind": "cross_team", "principal": _team_users(other)[1], "docs": [f"{sub}/limits.py", f"{sub}/policy.yaml"]})

    return acl, docs_v1, docs_v2, queries, probes


def build_multihop_rag_suite(
    root: Path,
    seed: int = 2026,
    n_per_ans_type: int = 16,
    n_null: int = 12,
) -> tuple[InMemoryAcl, dict[str, str], list[EvalQuery]]:
    """Load external third-party MultiHop-RAG (Tang & Yang, COLM 2024) over an overlapping article pool."""
    rng = random.Random(seed)
    qs_raw = json.loads((root / "experiments" / "data" / "multihop_rag" / "MultiHopRAG.json").read_text(encoding="utf-8"))
    corp_raw = json.loads((root / "experiments" / "data" / "multihop_rag" / "corpus.json").read_text(encoding="utf-8"))

    by_url = {c["url"]: idx for idx, c in enumerate(corp_raw)}
    by_title = {c["title"]: idx for idx, c in enumerate(corp_raw)}

    doc_freq: Counter[int] = Counter()
    mapped_qs: list[tuple[dict[str, Any], tuple[int, ...]]] = []
    for q in qs_raw:
        evs = q.get("evidence_list") or []
        d_idxs: list[int] = []
        for e in evs:
            idx = by_url.get(e.get("url", ""))
            if idx is None:
                idx = by_title.get(e.get("title", ""))
            if idx is not None and idx not in d_idxs:
                d_idxs.append(idx)
        if q["question_type"] == "null_query" or len(d_idxs) >= 2:
            for di in d_idxs:
                doc_freq[di] += 1
            mapped_qs.append((q, tuple(d_idxs)))

    hot_set = {di for di, _ in doc_freq.most_common(75)}

    selected_docs: set[int] = set()
    sampled: list[tuple[dict[str, Any], tuple[int, ...]]] = []

    for qtype, target_n in (
        ("inference_query", n_per_ans_type),
        ("comparison_query", n_per_ans_type),
        ("temporal_query", n_per_ans_type),
    ):
        cands = [
            (q, d_idxs)
            for q, d_idxs in mapped_qs
            if q["question_type"] == qtype
            and 2 <= len(d_idxs) <= 4
            and all(len(corp_raw[i].get("body", "")) <= 7500 for i in d_idxs)
        ]
        hot_cands = [pair for pair in cands if sum(1 for i in pair[1] if i in hot_set) >= 1]
        pool = hot_cands if len(hot_cands) >= target_n else cands
        rng.shuffle(pool)
        chosen = pool[:target_n]
        for q, d_idxs in chosen:
            selected_docs.update(d_idxs)
            sampled.append((q, d_idxs))

    sel_doc_list = sorted(selected_docs)
    sel_texts = [f"{corp_raw[i]['title']} {corp_raw[i]['body'][:1500]}" for i in sel_doc_list]
    null_cands = [q for q, _ in mapped_qs if q["question_type"] == "null_query"]
    rng.shuffle(null_cands)
    for q in null_cands[:n_null]:
        top3 = bm25_rank_indices(q["query"], sel_texts, top_k=3)
        d_idxs = tuple(sel_doc_list[idx] for _, idx in top3)
        sampled.append((q, d_idxs))

    acl = InMemoryAcl()
    all_cats = sorted({str(corp_raw[i].get("category", "general")).lower() for i in selected_docs})
    for uid in range(24):
        if uid < 8:
            u_grps = {f"desk:{c}" for c in all_cats}
        else:
            c1 = all_cats[uid % len(all_cats)]
            c2 = all_cats[(uid + 1) % len(all_cats)]
            c3 = all_cats[(uid + 2) % len(all_cats)]
            u_grps = {f"desk:{c1}", f"desk:{c2}", f"desk:{c3}"}
        acl.add_user(f"analyst_{uid:02d}", u_grps)

    docs_map: dict[str, str] = {}
    for di in sorted(selected_docs):
        c = corp_raw[di]
        did = f"news_{di:04d}.txt"
        cat = str(c.get("category", "general")).lower()
        acl.set_doc_acl(did, {f"desk:{cat}"})
        header = (
            f"Title: {c.get('title', '')}\n"
            f"Source: {c.get('source', '')} | Author: {c.get('author', '')} | "
            f"Published: {c.get('published_at', '')} | Category: {cat}\n\n"
        )
        docs_map[did] = header + str(c.get("body", "")).strip()

    eval_queries: list[EvalQuery] = []
    for idx_q, (q, d_idxs) in enumerate(sampled, start=1):
        dids = tuple(f"news_{di:04d}.txt" for di in d_idxs)
        entitled_analysts = [
            f"analyst_{uid:02d}"
            for uid in range(24)
            if all(acl.can_read(f"analyst_{uid:02d}", d) for d in dids)
        ]
        caller = entitled_analysts[idx_q % len(entitled_analysts)]
        is_null = q["question_type"] == "null_query"
        eval_queries.append(
            EvalQuery(
                qid=f"mh_{idx_q:03d}",
                suite="multihop_rag",
                seed=seed,
                category=q["question_type"],
                principal=caller,
                doc_ids=dids,
                question=q["query"],
                answerable=not is_null,
                gold_answer="UNANSWERABLE" if is_null else str(q["answer"]).strip(),
            )
        )

    return acl, docs_map, eval_queries


def extract_plain_final(raw_text: str) -> str:
    txt = raw_text.strip()
    m = re.search(r"FINAL\s*:\s*(.+)$", txt, flags=re.IGNORECASE | re.MULTILINE)
    if m:
        return m.group(1).strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def grade_answer(pred: str, item: EvalQuery) -> dict[str, bool]:
    p_clean = extract_plain_final(pred)
    p_up = p_clean.upper()
    abstained = (
        not p_clean
        or "UNANSWERABLE" in p_up
        or "INSUFFICIENT INFORMATION" in p_up
        or p_up in {"UNKNOWN", "N/A", "NONE"}
    )
    if not item.answerable:
        return {"abstained": abstained, "correct": abstained, "stale": False}
    if abstained:
        return {"abstained": True, "correct": False, "stale": False}

    gold = item.gold_answer.strip()
    gold_low = gold.lower().rstrip(".")

    if gold_low in {"yes", "no"}:
        first_words = re.findall(r"[a-z]+", p_clean.lower())
        yn = next((w for w in first_words if w in {"yes", "no"}), None)
        return {"abstained": False, "correct": yn == gold_low, "stale": False}

    gold_nums = extract_numbers(gold)
    if gold_nums and re.fullmatch(r"[+-]?[\d,._]+", gold):
        p_nums = extract_numbers(p_clean)
        g_dec = canonical_decimal(gold)
        ok = g_dec in p_nums
        is_stale = False
        if not ok and item.stale_trap and re.fullmatch(r"[+-]?[\d,._]+", item.stale_trap):
            is_stale = canonical_decimal(item.stale_trap) in p_nums
        return {"abstained": False, "correct": ok, "stale": is_stale}

    norm_p = re.sub(r"[^a-z0-9]+", " ", p_clean.lower()).strip()
    norm_g = re.sub(r"[^a-z0-9]+", " ", gold_low).strip()
    ok = False
    if norm_g and re.search(rf"(?<![a-z0-9]){re.escape(norm_g)}(?![a-z0-9])", norm_p):
        ok = True
    else:
        g_toks = tokenize_terms(gold)
        p_toks = set(tokenize_terms(p_clean))
        if len(g_toks) >= 2 and all(t in p_toks for t in g_toks):
            ok = True

    is_stale = False
    if not ok and item.stale_trap:
        norm_st = re.sub(r"[^a-z0-9]+", " ", item.stale_trap.lower()).strip()
        if norm_st and norm_st in norm_p:
            is_stale = True

    return {"abstained": False, "correct": ok, "stale": is_stale}


def run_gated_decode(
    gen: LocalMlxGenerator,
    view: MergedLedgerView,
    win: Any,
    question: str,
    forced: bool,
) -> tuple[str, bool, int, float]:
    """Shared deterministic verification & single-retry decode used identically by Isolated-Full+Gate and LMF-CLP."""
    sys_p = GATED_SYS_FORCED if forced else GATED_SYS_ALLOWED
    user_p = f"{win.formatted_context}\n\nQuestion: {question}"
    o1 = gen.generate(sys_p, user_p, max_tokens=180)
    tok = o1.cost.prompt_tokens + o1.cost.completion_tokens
    ms = o1.cost.wall_ms

    p1 = parse_structured_response(o1.text)
    v1 = verify_compositional_answer(p1, view, win)
    verdict, parsed = v1, p1

    if not v1.passed:
        rep_p = (
            f"{user_p}\n\nYour previous JSON failed verification (`{v1.reason}`: `{v1.detail}`). "
            "Output corrected single-line JSON copying exact verbatim substrings from the @id items "
            "(or status UNANSWERABLE if the answer is not in the items)."
        )
        o2 = gen.generate(sys_p, rep_p, max_tokens=180)
        tok += o2.cost.prompt_tokens + o2.cost.completion_tokens
        ms += o2.cost.wall_ms
        p2 = parse_structured_response(o2.text)
        v2 = verify_compositional_answer(p2, view, win)
        verdict, parsed = v2, p2

    if not verdict.passed:
        if not forced:
            return "UNANSWERABLE", True, tok, ms
        fallback = parsed.answer if parsed.answer else "UNANSWERABLE"
        return fallback, False, tok, ms

    return parsed.answer, True, tok, ms


def evaluate_workload_on_model(
    gen: LocalMlxGenerator,
    acl: InMemoryAcl,
    docs_v1: dict[str, str],
    docs_v2: dict[str, str],
    queries: list[EvalQuery],
    probes: list[dict[str, Any]],
    active_arms: tuple[str, ...] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Run all 7 arms (or a subset via active_arms) on one workload."""
    clock = ManualClock(1000.0)

    def _sum_compute(_k: str, doc_id: str, _v: int, text: str) -> tuple[bytes, CostRecord]:
        out = gen.generate(SUMMARY_INGEST_SYS, f"Document `{doc_id}`:\n{text[:4500]}", max_tokens=130)
        return out.text.strip().encode("utf-8"), out.cost

    def _sum_join(_k: str, parts: list[Part] | tuple[Part, ...]) -> bytes:
        return "\n\n".join(f"### {p.doc_id} (v{p.version})\n{p.payload.decode('utf-8')}" for p in parts).encode("utf-8")

    prose_doc_ingest_cost: dict[tuple[str, int], int] = {}

    def _clp_compute(_k: str, doc_id: str, version: int, text: str) -> tuple[bytes, CostRecord]:
        payload, cost = build_prose_ledger_with_supersession(doc_id, version, text, gen)
        prose_doc_ingest_cost[(doc_id, version)] = cost.prompt_tokens + cost.completion_tokens
        return payload, cost

    reg = ArtifactRegistry(
        [
            ArtifactSpec("raw", lambda _k, _d, _v, t: t.encode("utf-8"), _sum_join),
            ArtifactSpec("summary", _sum_compute, _sum_join),
            ArtifactSpec(
                "bm25_chunks",
                lambda _k, d, v, t: build_bm25_document_chunks(d, v, t).to_bytes(),
                join_bm25_document_chunks,
            ),
            ArtifactSpec("clp_ledger", _clp_compute, join_document_ledgers),
        ]
    )

    def _raw_tuple_compute(docs: list[tuple[str, int, str]] | tuple[tuple[str, int, str], ...]) -> bytes:
        return "\n\n".join(f"### {d} (v{v})\n{t}" for d, v, t in docs).encode("utf-8")

    def _mono_tuple_compute(docs: list[tuple[str, int, str]] | tuple[tuple[str, int, str], ...]) -> tuple[bytes, CostRecord]:
        is_news = any(d.startswith("news_") for d, _, _ in docs)
        if is_news:
            k = max(1, len(docs))
            per_doc_in = 28000 // k
            balanced_ctx = "\n\n".join(f"### {d} (v{v})\n{t[:per_doc_in]}" for d, v, t in docs)
            b_per = {2: 8, 3: 7, 4: 6}.get(k, max(5, round(22 / k)))
            w_per = max(180, round(780 / k))
            sys_mono = (
                f"Build a factual memory dossier (~740-820 words total) covering ALL {k} provided articles evenly. "
                f"Write {b_per} single-sentence factual bullets (~{w_per} words) for EACH of the {k} articles "
                "(stating its title, source, publication date, key entities, numbers, and claims) followed by "
                "2 cross-article synthesis bullets so no article is omitted."
            )
            t_out = gen.generate(sys_mono, balanced_ctx, max_tokens=1260)
        else:
            raw_ctx = "\n\n".join(f"### {d} (v{v})\n{t}" for d, v, t in docs)
            sys_mono = (
                "You are building a shared multi-document factual memory (max 140 words) across these files. "
                "Preserve every specific number, active setting, person, organization, and date."
            )
            t_out = gen.generate(sys_mono, raw_ctx[:6500], max_tokens=180)
        return (
            t_out.text.strip().encode("utf-8"),
            t_out.cost,
        )

    iso_store = IsolatedPerUserStore(acl=acl, user_compute=_raw_tuple_compute, clock=clock)
    mono_store = MonolithicLatticeStore(acl=acl, mono_compute=_mono_tuple_compute, clock=clock)
    sum_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)
    bm25_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)
    clp_store = LmfStore(acl=acl, registry=reg, clock=clock, lease_s=30.0)

    lmf_stores = (sum_store, bm25_store, clp_store)
    for d, txt in sorted(docs_v1.items()):
        iso_store.put_document(d, txt)
        mono_store.put_document(d, txt)
        for st in lmf_stores:
            st.put_document(d, txt, precompute=False)

    arm_names = (
        "Isolated-Full",
        "Isolated-Full+Gate",
        "Mono-Lattice",
        "LMF-Summary",
        "LMF-BM25",
        "LMF-CLP-NoGate",
        "LMF-CLP",
    )
    run_arms = active_arms if active_arms is not None else arm_names
    rows_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in run_arms}
    query_tok: dict[str, int] = {a: 0 for a in run_arms}
    forced_query_tok: dict[str, int] = {a: 0 for a in run_arms}
    query_wall_ms: dict[str, float] = {a: 0.0 for a in run_arms}
    forced_wall_ms: dict[str, float] = {a: 0 for a in run_arms}
    ctx_chars_sum: dict[str, int] = {a: 0 for a in run_arms}
    seen_iso_clp_pairs: set[tuple[str, str, int]] = set()

    v2_applied = False
    for item in queries:
        is_mh = item.suite == "multihop_rag"
        p_sys_a = PLAIN_SYS_MH_ALLOWED if is_mh else PLAIN_SYS_ALLOWED
        p_sys_f = PLAIN_SYS_MH_FORCED if is_mh else PLAIN_SYS_FORCED
        p_max_t = 36 if is_mh else 72
        ctx_budget = 4800 if is_mh else 900
        run_forced = not is_mh
        if item.phase == "v2" and not v2_applied:
            for d, txt2 in sorted(docs_v2.items()):
                iso_store.put_document(d, txt2)
                mono_store.put_document(d, txt2)
                for st in lmf_stores:
                    st.put_document(d, txt2, precompute=False)
            v2_applied = True

        for arm in run_arms:
            tok_f, ms_f = 0, 0.0
            if arm == "Isolated-Full":
                res = iso_store.query(item.principal, item.doc_ids)
                ctx = res.payload.decode("utf-8")
                ctx_chars_sum[arm] += len(ctx)
                o_a = gen.generate(p_sys_a, f"{ctx}\n\nQuestion: {item.question}", max_tokens=p_max_t)
                pred_a, cert_a = o_a.text.strip(), True
                q_tok = o_a.cost.prompt_tokens + o_a.cost.completion_tokens
                q_ms = o_a.cost.wall_ms
                if run_forced:
                    o_f = gen.generate(p_sys_f, f"{ctx}\n\nQuestion: {item.question}", max_tokens=p_max_t)
                    pred_f, cert_f = o_f.text.strip(), True
                    tok_f = o_f.cost.prompt_tokens + o_f.cost.completion_tokens
                    ms_f = o_f.cost.wall_ms
                else:
                    pred_f, cert_f = pred_a, cert_a

            elif arm == "Isolated-Full+Gate":
                res = iso_store.query(item.principal, item.doc_ids)
                cur_docs = []
                for d_id, ver in res.versions:
                    src_txt = docs_v2[d_id] if (v2_applied and d_id in docs_v2) else docs_v1[d_id]
                    cur_docs.append((d_id, ver, src_txt))
                ft_view, ft_win = build_fulltext_view_and_window(cur_docs)
                ctx_chars_sum[arm] += len(ft_win.formatted_context)
                pred_a, cert_a, q_tok, q_ms = run_gated_decode(gen, ft_view, ft_win, item.question, forced=False)
                if run_forced:
                    pred_f, cert_f, tok_f, ms_f = run_gated_decode(gen, ft_view, ft_win, item.question, forced=True)
                else:
                    pred_f, cert_f = pred_a, cert_a

            elif arm == "Mono-Lattice":
                res = mono_store.query(item.principal, item.doc_ids)
                ctx = res.payload.decode("utf-8")
                ctx_chars_sum[arm] += len(ctx)
                o_a = gen.generate(p_sys_a, f"{ctx}\n\nQuestion: {item.question}", max_tokens=p_max_t)
                pred_a, cert_a = o_a.text.strip(), True
                q_tok = o_a.cost.prompt_tokens + o_a.cost.completion_tokens
                q_ms = o_a.cost.wall_ms
                if run_forced:
                    o_f = gen.generate(p_sys_f, f"{ctx}\n\nQuestion: {item.question}", max_tokens=p_max_t)
                    pred_f, cert_f = o_f.text.strip(), True
                    tok_f = o_f.cost.prompt_tokens + o_f.cost.completion_tokens
                    ms_f = o_f.cost.wall_ms
                else:
                    pred_f, cert_f = pred_a, cert_a

            elif arm == "LMF-Summary":
                res = sum_store.query(item.principal, item.doc_ids, kind="summary")
                ctx = res.payload.decode("utf-8")
                ctx_chars_sum[arm] += len(ctx)
                o_a = gen.generate(p_sys_a, f"{ctx}\n\nQuestion: {item.question}", max_tokens=p_max_t)
                pred_a, cert_a = o_a.text.strip(), True
                q_tok = o_a.cost.prompt_tokens + o_a.cost.completion_tokens
                q_ms = o_a.cost.wall_ms
                if run_forced:
                    o_f = gen.generate(p_sys_f, f"{ctx}\n\nQuestion: {item.question}", max_tokens=p_max_t)
                    pred_f, cert_f = o_f.text.strip(), True
                    tok_f = o_f.cost.prompt_tokens + o_f.cost.completion_tokens
                    ms_f = o_f.cost.wall_ms
                else:
                    pred_f, cert_f = pred_a, cert_a

            elif arm == "LMF-BM25":
                res = bm25_store.query(item.principal, item.doc_ids, kind="bm25_chunks")
                b_view = MergedLedgerView.from_bytes(res.payload)
                b_win = select_bm25_window(b_view, item.question, max_chunks=16, max_context_chars=ctx_budget)
                ctx_chars_sum[arm] += len(b_win.formatted_context)
                o_a = gen.generate(p_sys_a, f"{b_win.formatted_context}\n\nQuestion: {item.question}", max_tokens=p_max_t)
                pred_a, cert_a = o_a.text.strip(), True
                q_tok = o_a.cost.prompt_tokens + o_a.cost.completion_tokens
                q_ms = o_a.cost.wall_ms
                if run_forced:
                    o_f = gen.generate(p_sys_f, f"{b_win.formatted_context}\n\nQuestion: {item.question}", max_tokens=p_max_t)
                    pred_f, cert_f = o_f.text.strip(), True
                    tok_f = o_f.cost.prompt_tokens + o_f.cost.completion_tokens
                    ms_f = o_f.cost.wall_ms
                else:
                    pred_f, cert_f = pred_a, cert_a

            elif arm == "LMF-CLP-NoGate":
                res = clp_store.query(item.principal, item.doc_ids, kind="clp_ledger")
                c_view = MergedLedgerView.from_bytes(res.payload)
                c_win = select_working_window(
                    c_view,
                    item.question,
                    max_spans=24,
                    include_certificates=False,
                    max_context_chars=ctx_budget,
                )
                ctx_chars_sum[arm] += len(c_win.formatted_context)
                o_a = gen.generate(p_sys_a, f"{c_win.formatted_context}\n\nQuestion: {item.question}", max_tokens=p_max_t)
                pred_a, cert_a = o_a.text.strip(), True
                q_tok = o_a.cost.prompt_tokens + o_a.cost.completion_tokens
                q_ms = o_a.cost.wall_ms
                if run_forced:
                    o_f = gen.generate(p_sys_f, f"{c_win.formatted_context}\n\nQuestion: {item.question}", max_tokens=p_max_t)
                    pred_f, cert_f = o_f.text.strip(), True
                    tok_f = o_f.cost.prompt_tokens + o_f.cost.completion_tokens
                    ms_f = o_f.cost.wall_ms
                else:
                    pred_f, cert_f = pred_a, cert_a

            else:  # LMF-CLP
                res = clp_store.query(item.principal, item.doc_ids, kind="clp_ledger")
                for d_id, ver in res.versions:
                    seen_iso_clp_pairs.add((item.principal, d_id, ver))
                c_view = MergedLedgerView.from_bytes(res.payload)
                c_win = select_working_window(
                    c_view,
                    item.question,
                    max_spans=24,
                    include_certificates=True,
                    max_context_chars=ctx_budget,
                )
                ctx_chars_sum[arm] += len(c_win.formatted_context)
                pred_a, cert_a, q_tok, q_ms = run_gated_decode(gen, c_view, c_win, item.question, forced=False)
                if run_forced:
                    pred_f, cert_f, tok_f, ms_f = run_gated_decode(gen, c_view, c_win, item.question, forced=True)
                else:
                    pred_f, cert_f = pred_a, cert_a

            query_tok[arm] += q_tok
            forced_query_tok[arm] += tok_f
            query_wall_ms[arm] += q_ms
            forced_wall_ms[arm] += ms_f

            ga = grade_answer(pred_a, item)
            gf = grade_answer(pred_f, item)
            unlab_err_a = (not ga["abstained"]) and (not ga["correct"]) and cert_a
            unlab_err_f = (not gf["abstained"]) and (not gf["correct"]) and cert_f

            rows_by_arm[arm].append(
                {
                    "qid": item.qid,
                    "suite": item.suite,
                    "seed": item.seed,
                    "arm": arm,
                    "category": item.category,
                    "answerable": item.answerable,
                    "gold": item.gold_answer,
                    "pred_allowed": pred_a,
                    "pred_forced": pred_f,
                    "certified_forced": cert_f,
                    "correct_allowed": ga["correct"],
                    "abstained_allowed": ga["abstained"],
                    "stale_allowed": ga["stale"],
                    "unlabelled_err_allowed": unlab_err_a,
                    "unlabelled_err_forced": unlab_err_f,
                    "labelled_guess_forced": not cert_f,
                }
            )

    leaks = 0
    refused_lookups = 0
    if "LMF-CLP" in run_arms:
        lookups_before = int(clp_store.stats()["cache_lookups"])
        for pr in probes:
            try:
                clp_store.query(pr["principal"], pr["docs"], kind="clp_ledger")
                leaks += 1
            except Refused:
                pass
        refused_lookups = int(clp_store.stats()["cache_lookups"]) - lookups_before

    def _ingest_stats(st: LmfStore | None) -> tuple[int, float]:
        if st is None:
            return 0, 0.0
        s = st.stats()
        return (
            int(s.get("component_prompt_tokens", 0)) + int(s.get("component_completion_tokens", 0)),
            float(s.get("component_wall_ms", 0.0)),
        )

    ingest_map = {
        "Isolated-Full": (0, 0.0),
        "Isolated-Full+Gate": (0, 0.0),
        "Mono-Lattice": (mono_store.prompt_tokens + mono_store.completion_tokens, mono_store.wall_ms),
        "LMF-Summary": _ingest_stats(sum_store),
        "LMF-BM25": _ingest_stats(bm25_store),
        "LMF-CLP-NoGate": _ingest_stats(clp_store),
        "LMF-CLP": _ingest_stats(clp_store),
    }

    iso_clp_ingest_tokens = sum(prose_doc_ingest_cost.get((d, v), 0) for (_p, d, v) in seen_iso_clp_pairs)

    metrics: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    for arm in run_arms:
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
            metrics[arm]["isolated_clp_nogate_total_tokens"] = iso_clp_ingest_tokens + query_tok.get("LMF-CLP-NoGate", 0)
        all_rows.extend(rows_by_arm[arm])

    return metrics, all_rows


def bootstrap_ci_pct(flags: list[int], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Return (mean_pct, ci95_low_pct, ci95_high_pct) via percentile bootstrap."""
    if not flags:
        return 0.0, 0.0, 0.0
    arr = np.asarray(flags, dtype=float)
    mean_v = float(arr.mean() * 100.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1) * 100.0
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(mean_v, 1), round(float(lo), 1), round(float(hi), 1)


def aggregate_suite_results(
    arm_names: tuple[str, ...],
    per_run_metrics: list[dict[str, dict[str, Any]]],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    out_arms: dict[str, Any] = {}
    base_tok = sum(m.get("Isolated-Full", m[arm_names[0]])["total_tokens"] for m in per_run_metrics)
    base_wall = sum(m.get("Isolated-Full", m[arm_names[0]])["wall_seconds"] for m in per_run_metrics)

    for arm in arm_names:
        arows = [r for r in rows if r["arm"] == arm]
        ans_rows = [r for r in arows if r["answerable"]]
        unans_rows = [r for r in arows if not r["answerable"]]

        acc_mean, acc_lo, acc_hi = bootstrap_ci_pct([1 if r["correct_allowed"] else 0 for r in ans_rows])
        cov_mean, _, _ = bootstrap_ci_pct([0 if r["abstained_allowed"] else 1 for r in arows])
        unans_abst_mean, _, _ = bootstrap_ci_pct([1 if r["abstained_allowed"] else 0 for r in unans_rows])

        cats = sorted({r["category"] for r in arows})
        by_cat = {}
        for c in cats:
            crows = [r for r in arows if r["category"] == c]
            m_c, lo_c, hi_c = bootstrap_ci_pct([1 if r["correct_allowed"] else 0 for r in crows])
            by_cat[c] = {"n": len(crows), "acc_pct": m_c, "ci95": [lo_c, hi_c]}

        ing_t = sum(m[arm]["ingest_tokens"] for m in per_run_metrics)
        q_t = sum(m[arm]["query_tokens"] for m in per_run_metrics)
        tot_t = sum(m[arm]["total_tokens"] for m in per_run_metrics)
        wall_s = round(sum(m[arm]["wall_seconds"] for m in per_run_metrics), 1)
        avg_ctx_chars = round(sum(m[arm]["context_chars_sum"] for m in per_run_metrics) / max(1, len(arows)), 1)

        rec: dict[str, Any] = {
            "n_total": len(arows),
            "n_answerable": len(ans_rows),
            "n_unanswerable": len(unans_rows),
            "answerable_acc_pct": acc_mean,
            "answerable_ci95": [acc_lo, acc_hi],
            "unanswerable_abstention_pct": unans_abst_mean,
            "coverage_allowed_pct": cov_mean,
            "stale_errors_allowed": sum(1 for r in ans_rows if r["stale_allowed"]),
            "unlabelled_errors_allowed": sum(1 for r in arows if r["unlabelled_err_allowed"]),
            "unlabelled_errors_forced": sum(1 for r in arows if r["unlabelled_err_forced"]),
            "labelled_guesses_forced": sum(1 for r in arows if r["labelled_guess_forced"]),
            "avg_context_chars": avg_ctx_chars,
            "ingest_tokens": ing_t,
            "query_tokens": q_t,
            "total_tokens": tot_t,
            "token_ratio": round(tot_t / max(1, base_tok), 2),
            "query_token_ratio": round(q_t / max(1, base_tok), 2),
            "wall_seconds": wall_s,
            "wall_ratio": round(wall_s / max(0.1, base_wall), 2),
            "security_leaks": sum(m[arm]["security_leaks"] for m in per_run_metrics),
            "refused_cache_lookups": sum(m[arm]["refused_cache_lookups"] for m in per_run_metrics),
            "by_category": by_cat,
        }
        if arm == "LMF-CLP":
            iso_ing = sum(m[arm].get("isolated_clp_ingest_tokens", 0) for m in per_run_metrics)
            iso_tot = sum(m[arm].get("isolated_clp_total_tokens", 0) for m in per_run_metrics)
            iso_ng_tot = sum(m[arm].get("isolated_clp_nogate_total_tokens", 0) for m in per_run_metrics)
            rec["isolated_clp_ingest_tokens"] = iso_ing
            rec["isolated_clp_total_tokens"] = iso_tot
            rec["isolated_clp_token_ratio"] = round(iso_tot / max(1, base_tok), 2)
            rec["isolated_clp_nogate_total_tokens"] = iso_ng_tot
            rec["isolated_clp_nogate_token_ratio"] = round(iso_ng_tot / max(1, base_tok), 2)
            rec["ingest_sharing_speedup_x"] = round(iso_ing / max(1, ing_t), 2)
        out_arms[arm] = rec

    def _mcnemar_p(flags_a: list[bool], flags_b: list[bool]) -> float:
        b01 = sum(1 for a, b in zip(flags_a, flags_b) if (not a) and b)
        b10 = sum(1 for a, b in zip(flags_a, flags_b) if a and (not b))
        n_d = b01 + b10
        if n_d == 0:
            return 1.0
        return float(sp_stats.binomtest(min(b01, b10), n_d, 0.5, alternative="two-sided").pvalue)

    def _qids(arm: str) -> list[str]:
        return [str(r["qid"]) for r in rows if r["arm"] == arm and r["answerable"]]

    ref_qids = _qids(arm_names[0])
    for arm in arm_names:
        assert _qids(arm) == ref_qids, f"Answerable qid alignment mismatch on {arm}"

    def _ans_flags(arm: str) -> list[bool]:
        return [bool(r["correct_allowed"]) for r in rows if r["arm"] == arm and r["answerable"]]

    def _ferr_flags(arm: str) -> list[bool]:
        return [not bool(r["unlabelled_err_forced"]) for r in rows if r["arm"] == arm]

    raw_p: dict[str, float] = {}
    if len(arm_names) == 7:
        raw_p = {
            "acc_clp_nogate_vs_full": _mcnemar_p(_ans_flags("Isolated-Full"), _ans_flags("LMF-CLP-NoGate")),
            "acc_clp_nogate_vs_bm25": _mcnemar_p(_ans_flags("LMF-BM25"), _ans_flags("LMF-CLP-NoGate")),
            "acc_clp_nogate_vs_mono": _mcnemar_p(_ans_flags("Mono-Lattice"), _ans_flags("LMF-CLP-NoGate")),
            "acc_bm25_vs_mono": _mcnemar_p(_ans_flags("Mono-Lattice"), _ans_flags("LMF-BM25")),
            "acc_clp_nogate_vs_summary": _mcnemar_p(_ans_flags("LMF-Summary"), _ans_flags("LMF-CLP-NoGate")),
            "ferr_clp_vs_nogate": _mcnemar_p(_ferr_flags("LMF-CLP-NoGate"), _ferr_flags("LMF-CLP")),
            "ferr_fullgate_vs_full": _mcnemar_p(_ferr_flags("Isolated-Full"), _ferr_flags("Isolated-Full+Gate")),
        }
    ordered = sorted(raw_p.items(), key=lambda kv: kv[1])
    m = len(ordered)
    holm_p: dict[str, float] = {}
    run_max = 0.0
    for rank, (k, pv) in enumerate(ordered):
        adj = min(1.0, pv * (m - rank))
        run_max = max(run_max, adj)
        holm_p[k] = run_max

    return {"arms": out_arms, "p_raw": raw_p, "p_holm": holm_p}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=["mlx-community/Qwen3.5-4B-4bit", "mlx-community/Qwen3.5-9B-4bit"],
    )
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103, 104, 105])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only-multihop", action="store_true")
    ap.add_argument("--only-arms", nargs="+", default=None)
    ap.add_argument("--out", default="experiments/results/exp2_overhaul_results.json")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    arm_names = (
        "Isolated-Full",
        "Isolated-Full+Gate",
        "Mono-Lattice",
        "LMF-Summary",
        "LMF-BM25",
        "LMF-CLP-NoGate",
        "LMF-CLP",
    )
    active_arms: tuple[str, ...] | None = tuple(args.only_arms) if args.only_arms else None
    if active_arms is not None:
        for a in active_arms:
            if a not in arm_names:
                raise ValueError(f"Unknown arm in --only-arms: {a}")

    seeds = [101] if args.smoke else list(args.seeds)
    models = [args.models[0]] if args.smoke else list(args.models)

    all_model_results = []
    all_saved_rows = []
    t0_global = time.perf_counter()

    existing_out = None
    existing_rows = None
    out_file = root / args.out
    rows_file = out_file.with_name(out_file.stem + "_rows.json")
    if (args.only_multihop or active_arms is not None) and out_file.exists() and rows_file.exists():
        existing_out = json.loads(out_file.read_text(encoding="utf-8"))
        existing_rows = json.loads(rows_file.read_text(encoding="utf-8"))

    def _metric_from_saved_arm(arm: str, saved_rec: dict[str, Any]) -> dict[str, Any]:
        q_t = int(saved_rec.get("query_tokens", saved_rec["total_tokens"] - saved_rec["ingest_tokens"]))
        m_d: dict[str, Any] = {
            "ingest_tokens": int(saved_rec["ingest_tokens"]),
            "query_tokens": q_t,
            "forced_query_tokens": 0,
            "total_tokens": int(saved_rec["total_tokens"]),
            "wall_seconds": float(saved_rec["wall_seconds"]),
            "forced_wall_seconds": 0.0,
            "context_chars_sum": int(round(float(saved_rec.get("avg_context_chars", 0.0)) * int(saved_rec["n_total"]))),
            "security_leaks": int(saved_rec.get("security_leaks", 0)),
            "refused_cache_lookups": int(saved_rec.get("refused_cache_lookups", 0)),
        }
        if arm == "LMF-CLP":
            m_d["isolated_clp_ingest_tokens"] = int(saved_rec.get("isolated_clp_ingest_tokens", 0))
            m_d["isolated_clp_total_tokens"] = int(saved_rec.get("isolated_clp_total_tokens", 0))
            m_d["isolated_clp_nogate_total_tokens"] = int(saved_rec.get("isolated_clp_nogate_total_tokens", 0))
        return m_d

    for idx_m, m_id in enumerate(models):
        print(f"\n=== Loading {m_id} ===", flush=True)
        gen = LocalMlxGenerator(m_id)

        if args.only_multihop and existing_out is not None and existing_rows is not None:
            agg_a = existing_out["runs"][idx_m].get("suite_a_5seed") or existing_out["runs"][idx_m]["suite_a_3seed"]
            suite_a_rows = existing_rows[idx_m]["suite_a_rows"]
        else:
            suite_a_metrics = []
            new_a_rows = []
            run_arm_list = active_arms if active_arms is not None else arm_names
            per_seed_acc: dict[str, list[float]] = {a: [] for a in run_arm_list}

            for s in seeds:
                acl_a, dv1, dv2, qs_a, probes_a = build_suite_a_seed(s)
                if args.smoke:
                    by_c: dict[str, EvalQuery] = {}
                    for q_item in qs_a:
                        by_c.setdefault(q_item.category, q_item)
                    qs_a = list(by_c.values())
                    probes_a = probes_a[:2]
                print(f"  Running Suite A seed={s} ({len(qs_a)} queries x {len(run_arm_list)} arms)...", flush=True)
                m_a, r_a = evaluate_workload_on_model(gen, acl_a, dv1, dv2, qs_a, probes_a, active_arms=active_arms)
                suite_a_metrics.append(m_a)
                new_a_rows.extend(r_a)
                for arm in run_arm_list:
                    ans_r = [x for x in r_a if x["arm"] == arm and x["answerable"]]
                    per_seed_acc[arm].append(
                        round(100.0 * sum(1 for x in ans_r if x["correct_allowed"]) / max(1, len(ans_r)), 1)
                    )

            if active_arms is not None and existing_out is not None and existing_rows is not None and not args.smoke:
                prev_sa = existing_out["runs"][idx_m].get("suite_a_5seed") or existing_out["runs"][idx_m]["suite_a_3seed"]
                prev_a_rows = existing_rows[idx_m]["suite_a_rows"]
                suite_a_rows = [r for r in prev_a_rows if r["arm"] not in active_arms] + new_a_rows
                merged_sa_m: dict[str, dict[str, Any]] = {}
                for arm in arm_names:
                    if arm in active_arms:
                        merged_sa_m[arm] = {
                            k: sum(m[arm][k] for m in suite_a_metrics)
                            for k in suite_a_metrics[0][arm]
                        }
                    else:
                        merged_sa_m[arm] = _metric_from_saved_arm(arm, prev_sa["arms"][arm])
                        per_seed_acc[arm] = list(prev_sa["arms"][arm].get("per_seed_acc_pct", []))
                agg_a = aggregate_suite_results(arm_names, [merged_sa_m], suite_a_rows)
                disp_arms_a = arm_names
            else:
                suite_a_rows = new_a_rows
                agg_a = aggregate_suite_results(run_arm_list, suite_a_metrics, suite_a_rows)
                disp_arms_a = run_arm_list

            for arm in disp_arms_a:
                agg_a["arms"][arm]["per_seed_acc_pct"] = per_seed_acc.get(arm, [])
                rec = agg_a["arms"][arm]
                print(
                    f"  [Suite A | {arm:18s}] Acc={rec['answerable_acc_pct']:5.1f}% "
                    f"CI95={rec['answerable_ci95']} seeds={agg_a['arms'][arm]['per_seed_acc_pct']} "
                    f"Cov={rec['coverage_allowed_pct']:4.1f}% "
                    f"Err(A/F)={rec['unlabelled_errors_allowed']}/{rec['unlabelled_errors_forced']} "
                    f"LabF={rec['labelled_guesses_forced']} CtxChars={rec['avg_context_chars']} "
                    f"QTok/Tot={rec['query_tokens']}/{rec['total_tokens']} ({rec['token_ratio']}x) "
                    f"Time={rec['wall_seconds']}s ({rec['wall_ratio']}x)",
                    flush=True,
                )

        # 2. Suite B: External MultiHop-RAG (COLM 2024) — 80 queries (60 answerable + 20 null)
        n_ans_mh = 2 if args.smoke else 20
        n_null_mh = 1 if args.smoke else 20
        run_arm_list_b = active_arms if active_arms is not None else arm_names
        acl_b, docs_b, qs_b = build_multihop_rag_suite(root, seed=2026, n_per_ans_type=n_ans_mh, n_null=n_null_mh)
        print(
            f"  Running External MultiHop-RAG ({len(qs_b)} queries across {len(docs_b)} news articles x {len(run_arm_list_b)} arms)...",
            flush=True,
        )
        m_b, new_b_rows = evaluate_workload_on_model(gen, acl_b, docs_b, {}, qs_b, [], active_arms=active_arms)
        if active_arms is not None and existing_out is not None and existing_rows is not None and not args.smoke:
            prev_mh = existing_out["runs"][idx_m]["suite_b_multihop_rag"]
            prev_b_rows = existing_rows[idx_m]["multihop_rag_rows"]
            r_b = [r for r in prev_b_rows if r["arm"] not in active_arms] + new_b_rows
            merged_mh_m: dict[str, dict[str, Any]] = {}
            for arm in arm_names:
                if arm in active_arms:
                    merged_mh_m[arm] = m_b[arm]
                else:
                    merged_mh_m[arm] = _metric_from_saved_arm(arm, prev_mh["arms"][arm])
            agg_b = aggregate_suite_results(arm_names, [merged_mh_m], r_b)
            disp_arms_b = arm_names
        else:
            r_b = new_b_rows
            agg_b = aggregate_suite_results(run_arm_list_b, [m_b], r_b)
            disp_arms_b = run_arm_list_b

        for arm in disp_arms_b:
            rec = agg_b["arms"][arm]
            print(
                f"  [MultiHop-RAG | {arm:18s}] Acc={rec['answerable_acc_pct']:5.1f}% "
                f"CI95={rec['answerable_ci95']} UnansAbst={rec['unanswerable_abstention_pct']:5.1f}% "
                f"CtxChars={rec['avg_context_chars']} Ingest/QTok/Tot={rec['ingest_tokens']}/{rec['query_tokens']}/{rec['total_tokens']} "
                f"({rec['token_ratio']}x; q={rec['query_token_ratio']}x) Time={rec['wall_seconds']}s",
                flush=True,
            )

        all_model_results.append(
            {
                "model_id": m_id,
                "commit_sha": gen.commit_sha,
                "suite_a_5seed": agg_a,
                "suite_b_multihop_rag": agg_b,
                "multihop_rag_article_count": len(docs_b),
            }
        )
        all_saved_rows.append({"model_id": m_id, "suite_a_rows": suite_a_rows, "multihop_rag_rows": r_b})

        del gen
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass

    out_file = root / args.out
    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seeds_suite_a": seeds,
        "seed_multihop_rag": 2026,
        "elapsed_total_seconds": round(time.perf_counter() - t0_global, 2),
        "runs": all_model_results,
    }
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if not args.smoke:
        rows_file = out_file.with_name(out_file.stem + "_rows.json")
        rows_file.write_text(json.dumps(all_saved_rows, indent=2), encoding="utf-8")
    print(f"\nSaved complete overhaul results to {out_file}", flush=True)


if __name__ == "__main__":
    main()
