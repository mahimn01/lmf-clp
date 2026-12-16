"""Experiment 2 (Overhaul v2 — Frozen Protocol PREREG_V2_OVERHAUL):
10-Arm 1-Variable-at-a-Time Deconfounded QA Overhaul on Qwen3.5-4B-4bit and Qwen3.5-9B-4bit.

Arms (all executed in one process per model):
  1. No-Context          (question-only prior floor)
  2. Isolated-Full       (per-user raw full documents, no gate)
  3. Isolated-Full+Gate  (per-user raw full documents + deterministic verifier gate)
  4. Mono-Lattice        (tuple-scoped multi-doc dossier; nominal target; realized v2 contexts were 17-44% shorter than retrieval)
  5. LMF-Summary         (shared per-document 80-word abstractive summary)
  6. LMF-BM25            (overlapping 3-segment chunks, matched char budget, 0 ingest tokens)
  7. LMF-BM25-NoOverlap  (non-overlapping 3-segment chunks, matched char budget, 0 ingest tokens)
  8. LMF-CLP-NoSup       (AST/YAML/paragraph span ledger WITHOUT supersession pass, 0 ingest tokens, matched BM25 text)
  9. LMF-CLP-NoGate      (identical span ledger WITH per-prose-doc supersession pass, matched BM25 text)
 10. LMF-CLP             (LMF-CLP-NoGate + deterministic quote/expression verifier gate)

Suites:
  - Suite A v2: 5 seeds (101..105) x 30 distinct templates (24 answerable + 6 unanswerable = 150 queries)
    over realistic ~2.7k-char engineering docs (limits.py, policy.yaml, 6-paragraph Monday->Tuesday->Thursday
    postmortem.md) at 1,400-char retrieval budget, uniform max_tokens=210, balanced Yes/No within every template,
    and symmetric forced-mode prompting.
  - Suite B v2: External MultiHop-RAG (Tang & Yang, COLM 2024), N=160 (40 inference, 40 comparison, 40 temporal,
    40 null), max_body_chars=12,000, answerable article frequency capped <= 6 (up to 14 incl. nulls), nominal 4,800-char budget.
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
    build_bm25_nonoverlap_chunks,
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
REPLICATION_MODES = (
    "optimistic_async",
    "quorum_strict",
    "leader_lease",
    "raft_majority",
    "dual_sync",
    "semi_sync_ring",
    "epoch_fenced",
    "witness_quorum",
)

ARM_NAMES: tuple[str, ...] = (
    "No-Context",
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

NOCTX_SYS = (
    "Answer the question concisely from general knowledge alone. "
    "Output ONLY `FINAL: <concise value, entity, or Yes/No>` on a single line."
)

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
    "Do NOT abstain or output UNANSWERABLE; always output status ANSWER with your single best answer and verbatim quote(s)."
)

SUMMARY_INGEST_SYS = (
    "Summarize this document in at most 80 words for teammates, preserving the most important facts, "
    "numbers, entities, and currently active settings."
)

MD_SUPERSESSION_SYS = (
    "You are indexing numbered paragraphs [P1..Pn] of a document. "
    "Identify any earlier paragraph numbers whose operational settings were explicitly replaced or superseded "
    "by a later permanent active paragraph in the SAME document. Output single-line JSON: "
    '{"superseded":[<1-based paragraph ints>],"active":[<1-based paragraph int that replaced them>]}. '
    'If no paragraph explicitly supersedes an earlier operational setting, output {"superseded":[],"active":[]}.'
)


@dataclass(frozen=True)
class EvalQuery:
    qid: str
    template_id: str
    suite: str  # "suite_a" or "multihop_rag"
    seed: int
    category: str
    principal: str
    doc_ids: tuple[str, ...]
    question: str
    answerable: bool
    gold_answer: str
    stale_traps: tuple[str, ...] = ()
    phase: str = "v1"


def _prep_prose_spans(doc_id: str, version: int, text: str) -> tuple[ClpDocumentLedger, tuple[AddressedSpan, ...], Sequence[AddressedSpan], str, str]:
    """Build deterministic verbatim spans with article title/source prefixing for .txt news articles."""
    base = build_document_ledger(doc_id, version, text)
    spans_to_index: tuple[AddressedSpan, ...] = base.spans
    raw_spans_for_sup: Sequence[AddressedSpan] = base.spans
    meta_hdr = ""
    mr = base.merkle_root
    if doc_id.endswith(".txt"):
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
    return base, spans_to_index, raw_spans_for_sup, meta_hdr, mr


def build_prose_ledger_nosup(doc_id: str, version: int, text: str) -> tuple[bytes, CostRecord]:
    """Deterministic AST/YAML/paragraph span ledger WITHOUT LLM supersession pass (0 ingestion tokens)."""
    base, spans_to_index, _, _, mr = _prep_prose_spans(doc_id, version, text)
    ledger = ClpDocumentLedger(
        doc_id=doc_id,
        version=version,
        doc_sha256=base.doc_sha256,
        merkle_root=mr,
        spans=spans_to_index,
        claims=base.claims,
    )
    return ledger.to_bytes(), CostRecord(0, 0, 0.0)


def build_prose_ledger_with_supersession(
    doc_id: str,
    version: int,
    text: str,
    gen: LocalMlxGenerator,
    sup_log: list[dict[str, Any]] | None = None,
) -> tuple[bytes, CostRecord]:
    """Span ledger WITH per-prose-doc LLM supersession pass (isolates supersession vs. build_prose_ledger_nosup)."""
    base, spans_to_index, raw_spans_for_sup, meta_hdr, mr = _prep_prose_spans(doc_id, version, text)
    if not (doc_id.endswith(".md") or doc_id.endswith(".txt")):
        return base.to_bytes(), CostRecord(0, 0, 0.0)

    max_p = 12 if doc_id.endswith(".txt") else len(raw_spans_for_sup)
    numbered_body = "\n\n".join(
        f"[P{i}] {s.text[:360] if doc_id.endswith('.txt') else s.text}"
        for i, s in enumerate(raw_spans_for_sup[:max_p], start=1)
    )
    numbered = f"{meta_hdr}\n\n{numbered_body}" if meta_hdr else numbered_body
    out = gen.generate(MD_SUPERSESSION_SYS, numbered, max_tokens=80)
    extra_claims: list[ClaimRecord] = list(base.claims)
    raw = out.text.strip()
    sup_idxs: list[int] = []
    act_idxs: list[int] = []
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

    if sup_log is not None:
        sup_log.append(
            {
                "doc_id": doc_id,
                "version": version,
                "n_spans": len(spans_to_index),
                "superseded_idxs": sup_idxs,
                "active_idxs": act_idxs,
            }
        )

    ledger = ClpDocumentLedger(
        doc_id=doc_id,
        version=version,
        doc_sha256=base.doc_sha256,
        merkle_root=mr,
        spans=spans_to_index,
        claims=tuple(extra_claims),
    )
    return ledger.to_bytes(), out.cost


def build_suite_a_v2_seed(
    seed: int,
) -> tuple[InMemoryAcl, dict[str, str], dict[str, str], list[EvalQuery], list[dict[str, Any]]]:
    """Suite A v2: 30 distinct templates/seed (24 answerable + 6 unanswerable), realistic ~2.7k-char
    engineering files with 6-paragraph Monday->Tuesday->Thursday changelogs, and independently balanced
    Yes/No polarity within every single boolean template across seeds 101..105.
    """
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

    # Balanced Yes/No parity tables across seeds 101..105 for each of the 8 boolean templates
    seed_ord = (seed - 101) % 5

    def _want_true(tpl_slot: int) -> bool:
        # 5-seed pattern with 2 or 3 Trues per template, alternating overall so total Yes == total No
        patterns = (
            (True, False, True, False, True),   # 3T 2F
            (True, False, True, False, True),   # inverted by T14 -> 2T 3F
            (False, True, False, True, False),  # 2T 3F
            (True, True, False, False, True),   # 3T 2F
            (False, False, True, True, False),  # 2T 3F
            (True, False, False, True, True),   # 3T 2F
            (False, True, True, False, False),  # 2T 3F
            (True, False, True, False, False),  # 2T 3F
        )
        return patterns[tpl_slot % len(patterns)][seed_ord]

    # Assign each service its boolean parities cleanly (each boolean template reads a dedicated service index)
    for idx_s, sub in enumerate(SUBSYSTEMS):
        hard_to = rng.randrange(1200, 1950, 50)
        hard_to_v2 = hard_to + rng.randrange(250, 550, 50)
        backoff = rng.randrange(150, 350, 25)
        jitter = rng.randrange(40, 130, 10)
        pool_sz = rng.randrange(32, 96, 8)
        pool_sz_v2 = pool_sz + rng.randrange(16, 48, 8)
        queue_slots = rng.randrange(256, 640, 32)
        burst_cap = rng.randrange(700, 1150, 50)
        burst_cap_v2 = burst_cap + rng.randrange(150, 400, 50)
        batch_flush = rng.randrange(250, 650, 50)
        half_open = rng.randrange(6, 24, 2)

        # Balance SLA_CEILING_MS vs WORKER_HARD_TIMEOUT_MS + BURST_RATE_CAP (used by T13, T14)
        # Ensure SLA > hard_to + backoff always so T07 is clean positive
        hb_sum = hard_to + burst_cap
        if _want_true(0 if idx_s % 2 == 0 else 1):
            sla_ceil = hb_sum + rng.randrange(150, 500, 50)
        else:
            sla_ceil = hb_sum - rng.randrange(100, 300, 50)
        # Ensure v2 comparison (T24) is also balanced independently
        hb_sum_v2 = hard_to_v2 + burst_cap_v2
        if _want_true(7):
            sla_ceil_v2 = hb_sum_v2 + rng.randrange(150, 450, 50)
        else:
            sla_ceil_v2 = hb_sum_v2 - rng.randrange(150, 450, 50)

        # Balance HEARTBEAT_GRACE_MS vs BATCH_FLUSH_INTERVAL_MS + RETRY_BACKOFF_MS (T17)
        fb_sum = batch_flush + backoff
        if _want_true(4):
            hb_grace = fb_sum + rng.randrange(100, 350, 50)
        else:
            hb_grace = max(150, fb_sum - rng.randrange(100, 300, 50))

        # Balance SOCKET_KEEPALIVE_MS vs SLA_CEILING_MS + HEARTBEAT_GRACE_MS (T15)
        sh_sum = sla_ceil + hb_grace
        if _want_true(2):
            keepalive = sh_sum + rng.randrange(200, 800, 100)
        else:
            keepalive = sh_sum - rng.randrange(200, 700, 100)

        # Balance DB_POOL + QUEUE_BUFFER vs BURST_RATE_CAP (T16)
        if _want_true(3):
            queue_slots = max(queue_slots, burst_cap - pool_sz + rng.randrange(64, 224, 32))
        else:
            queue_slots = min(queue_slots, max(96, burst_cap - pool_sz - rng.randrange(64, 192, 32)))

        # Balance MAX_INFLIGHT vs DB_POOL + CIRCUIT_HALF_OPEN_PROBES (T18)
        pc_sum = pool_sz + half_open
        if _want_true(5):
            max_inflight = pc_sum + rng.randrange(20, 90, 10)
        else:
            max_inflight = max(12, pc_sum - rng.randrange(12, 36, 4))

        # 3-stage postmortem changelog: Monday (old) -> Tuesday (mid) -> Thursday (new/active)
        old_mode = REPLICATION_MODES[(idx_s + seed) % len(REPLICATION_MODES)]
        mid_mode = REPLICATION_MODES[(idx_s + seed + 3) % len(REPLICATION_MODES)]
        new_mode = REPLICATION_MODES[(idx_s + seed + 5) % len(REPLICATION_MODES)]

        old_trip = rng.randrange(22, 34, 2)
        mid_trip = rng.randrange(12, 20, 2)
        new_trip = rng.randrange(4, 10, 2)

        old_drain = rng.randrange(95, 145, 5)
        mid_drain = rng.randrange(55, 85, 5)
        new_drain = rng.randrange(15, 45, 5)
        esc_min = rng.randrange(5, 14, 1)

        # Balance new_drain > key_grace_hours (T06)
        if _want_true(6):
            key_grace = max(4, new_drain - rng.randrange(4, 12, 2))
        else:
            key_grace = new_drain + rng.randrange(6, 20, 2)

        canary_pct = rng.randrange(5, 25, 5)
        peak_q = rng.randrange(1200, 4800, 200)
        p99_ms = rng.randrange(420, 980, 20)
        snap_days = rng.randrange(14, 56, 7)
        shard_cnt = rng.randrange(8, 32, 4)
        audit_days = rng.randrange(30, 180, 30)
        quorum_min = rng.randrange(3, 7, 1)
        err_budget = rng.randrange(1, 5, 1)
        max_deploys = rng.randrange(2, 8, 1)
        log_sample = rng.randrange(5, 30, 5)

        vals[sub] = {
            "hard_to": hard_to,
            "hard_to_v2": hard_to_v2,
            "backoff": backoff,
            "jitter": jitter,
            "pool_sz": pool_sz,
            "pool_sz_v2": pool_sz_v2,
            "keepalive": keepalive,
            "queue_slots": queue_slots,
            "batch_flush": batch_flush,
            "hb_grace": hb_grace,
            "half_open": half_open,
            "max_inflight": max_inflight,
            "sla_ceil": sla_ceil,
            "sla_ceil_v2": sla_ceil_v2,
            "burst_cap": burst_cap,
            "burst_cap_v2": burst_cap_v2,
            "esc_min": esc_min,
            "key_grace": key_grace,
            "old_mode": old_mode,
            "mid_mode": mid_mode,
            "new_mode": new_mode,
            "old_trip": old_trip,
            "mid_trip": mid_trip,
            "new_trip": new_trip,
            "old_drain": old_drain,
            "mid_drain": mid_drain,
            "new_drain": new_drain,
        }

        def _mk_py(hto: int, psz: int) -> str:
            return (
                f'"""Production worker runtime limits and circuit parameters for {sub}."""\n\n'
                f"WORKER_HARD_TIMEOUT_MS = {hto}\n"
                f"RETRY_BACKOFF_MS = {backoff}\n"
                f"MAX_JITTER_MS = {jitter}\n"
                f"DB_POOL_CONNECTIONS = {psz}\n"
                f"SOCKET_KEEPALIVE_MS = {keepalive}\n"
                f"QUEUE_BUFFER_SLOTS = {queue_slots}\n"
                f"BATCH_FLUSH_INTERVAL_MS = {batch_flush}\n"
                f"HEARTBEAT_GRACE_MS = {hb_grace}\n"
                f"CIRCUIT_HALF_OPEN_PROBES = {half_open}\n"
                f"MAX_INFLIGHT_REQUESTS = {max_inflight}\n\n"
                f"def compute_effective_budget(extra_ms: int = {jitter}) -> int:\n"
                f'    """Return bounded worker execution allowance including retry headroom."""\n'
                f"    return WORKER_HARD_TIMEOUT_MS + RETRY_BACKOFF_MS + extra_ms\n"
            )

        def _mk_yaml(sc: int, bc: int) -> str:
            return (
                f"# Production SLO and operational governance policy for {sub}\n"
                f"service_name: {sub}\n"
                f"SLA_CEILING_MS: {sc}\n"
                f"BURST_RATE_CAP: {bc}\n"
                f"AUDIT_RETENTION_DAYS: {audit_days}\n"
                f"TLS_MIN_VERSION: 1.3\n"
                f"FAILOVER_QUORUM_MIN: {quorum_min}\n"
                f"CANARY_ERROR_BUDGET_PCT: {err_budget}\n"
                f"MAX_CONCURRENT_DEPLOYS: {max_deploys}\n"
                f"LOG_SAMPLE_RATE_PCT: {log_sample}\n"
                f"INCIDENT_ESCALATION_MIN: {esc_min}\n"
                f"KEY_GRACE_HOURS: {key_grace}\n"
            )

        docs_v1[f"{sub}/limits.py"] = _mk_py(hard_to, pool_sz)
        docs_v2[f"{sub}/limits.py"] = _mk_py(hard_to_v2, pool_sz_v2)
        docs_v1[f"{sub}/policy.yaml"] = _mk_yaml(sla_ceil, burst_cap)
        docs_v2[f"{sub}/policy.yaml"] = _mk_yaml(sla_ceil_v2, burst_cap_v2)

        # Realistic 6-paragraph postmortem with Monday -> Tuesday -> Thursday supersession chain
        docs_v1[f"{sub}/postmortem.md"] = (
            f"# Reliability Postmortem and Rollout Log: {sub.title()} Service\n\n"
            f"When the regional brownout began on Monday morning, the {sub} service was operating with "
            f"replication mode set to {old_mode}, a circuit breaker trip threshold of {old_trip} "
            f"faults per minute, and a failover drain timeout of {old_drain} seconds across primary clusters.\n\n"
            f"Initial telemetry traces from the Monday alert window recorded a peak ingress queue depth of "
            f"{peak_q} pending jobs and p99 tail latency of {p99_ms} milliseconds while the canary rollout "
            f"allocation remained pinned at {canary_pct} percent of traffic.\n\n"
            f"During Tuesday afternoon incident containment, the on-call engineer applied a temporary "
            f"mitigation that replaced Monday's settings: replication mode was moved to {mid_mode}, "
            f"the circuit breaker trip threshold was lowered to {mid_trip} faults per minute, and the "
            f"failover drain timeout was adjusted to {mid_drain} seconds pending load verification.\n\n"
            f"Capacity engineering simultaneously verified that cold-archive storage spans {shard_cnt} "
            f"independent shards with a snapshot retention window of {snap_days} days, confirming that "
            f"background compaction did not contribute to regional saturation.\n\n"
            f"As a permanent production change deployed on Thursday, the {sub} team explicitly replaced "
            f"both the Monday baseline and the Tuesday temporary mitigation: replication mode was switched "
            f"to {new_mode}, the circuit breaker trip threshold was set to {new_trip} faults per minute, "
            f"and the failover drain timeout was fixed at {new_drain} seconds. These Thursday settings remain active today.\n\n"
            f"Post-incident sign-off noted that all dashboards and alerting runbooks for the {sub} service "
            f"now track the finalized production topology and weekly chaos-drill verification schedules.\n"
        )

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

    def _add(
        tid: str,
        cat: str,
        sub: str,
        user_slot: int,
        dids: tuple[str, ...],
        q_txt: str,
        ans: str,
        *,
        answerable: bool = True,
        stale: tuple[str, ...] = (),
        phase: str = "v1",
    ) -> None:
        queries.append(
            EvalQuery(
                qid=f"s{seed}_{tid}",
                template_id=tid,
                suite="suite_a",
                seed=seed,
                category=cat,
                principal=_team_users(sub)[user_slot % 6],
                doc_ids=dids,
                question=q_txt,
                answerable=answerable,
                gold_answer=ans,
                stale_traps=stale,
                phase=phase,
            )
        )

    # Category 1: prose_supersession (6 distinct templates T01..T06)
    s = SUBSYSTEMS[0]
    v = vals[s]
    _add(
        "T01", "prose_supersession", s, 0, (f"{s}/postmortem.md", f"{s}/policy.yaml"),
        f"According to the {s} postmortem and rollout log, what replication mode is currently active in production today?",
        str(v["new_mode"]), stale=(str(v["old_mode"]), str(v["mid_mode"])),
    )

    s = SUBSYSTEMS[1]
    v = vals[s]
    _add(
        "T02", "prose_supersession", s, 1, (f"{s}/postmortem.md", f"{s}/policy.yaml"),
        f"In the {s} service, what is the currently active circuit breaker trip threshold in faults per minute?",
        str(v["new_trip"]), stale=(str(v["old_trip"]), str(v["mid_trip"])),
    )

    s = SUBSYSTEMS[2]
    v = vals[s]
    _add(
        "T03", "prose_supersession", s, 2, (f"{s}/postmortem.md", f"{s}/limits.py"),
        f"In the {s} service postmortem, what failover drain timeout in seconds remains active today?",
        str(v["new_drain"]), stale=(str(v["old_drain"]), str(v["mid_drain"])),
    )

    s = SUBSYSTEMS[3]
    v = vals[s]
    _add(
        "T04", "prose_supersession", s, 3, (f"{s}/postmortem.md", f"{s}/limits.py"),
        f"For the {s} service, what is the worker DB pool connections count plus the currently active circuit breaker trip threshold?",
        str(v["pool_sz"] + v["new_trip"]),
        stale=(str(v["pool_sz"] + v["old_trip"]), str(v["pool_sz"] + v["mid_trip"])),
    )

    s = SUBSYSTEMS[4]
    v = vals[s]
    _add(
        "T05", "prose_supersession", s, 4, (f"{s}/postmortem.md", f"{s}/policy.yaml"),
        f"For the {s} service, what is the currently active failover drain timeout minus the policy incident escalation minutes?",
        str(v["new_drain"] - v["esc_min"]),
        stale=(str(v["old_drain"] - v["esc_min"]), str(v["mid_drain"] - v["esc_min"])),
    )

    s = SUBSYSTEMS[5]
    v = vals[s]
    _add(
        "T06", "prose_supersession", s, 5, (f"{s}/postmortem.md", f"{s}/policy.yaml"),
        f"In the {s} service, is the currently active failover drain timeout strictly greater than the policy key grace hours? Answer Yes or No.",
        "Yes" if v["new_drain"] > v["key_grace"] else "No",
    )

    # Category 2: multi_step_arith (6 distinct templates T07..T12)
    s = SUBSYSTEMS[0]
    v = vals[s]
    _add(
        "T07", "multi_step_arith", s, 1, (f"{s}/limits.py", f"{s}/policy.yaml", f"{s}/postmortem.md"),
        f"For the {s} service, compute the policy SLA ceiling in milliseconds minus both the worker hard timeout and the retry backoff.",
        str(v["sla_ceil"] - v["hard_to"] - v["backoff"]),
    )

    s = SUBSYSTEMS[1]
    v = vals[s]
    _add(
        "T08", "multi_step_arith", s, 2, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"In the {s} worker limits, what is the worker hard timeout plus the retry backoff minus the max jitter in milliseconds?",
        str(v["hard_to"] + v["backoff"] - v["jitter"]),
    )

    s = SUBSYSTEMS[2]
    v = vals[s]
    _add(
        "T09", "multi_step_arith", s, 3, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"For the {s} service, compute the queue buffer slots plus the max inflight requests minus the DB pool connections.",
        str(v["queue_slots"] + v["max_inflight"] - v["pool_sz"]),
    )

    s = SUBSYSTEMS[3]
    v = vals[s]
    _add(
        "T10", "multi_step_arith", s, 4, (f"{s}/limits.py", f"{s}/policy.yaml", f"{s}/postmortem.md"),
        f"For the {s} service, compute the socket keepalive milliseconds minus the worker hard timeout minus the heartbeat grace milliseconds.",
        str(v["keepalive"] - v["hard_to"] - v["hb_grace"]),
    )

    s = SUBSYSTEMS[4]
    v = vals[s]
    _add(
        "T11", "multi_step_arith", s, 5, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"For the {s} service, what is the policy SLA ceiling minus the batch flush interval plus the max jitter in milliseconds?",
        str(v["sla_ceil"] - v["batch_flush"] + v["jitter"]),
    )

    s = SUBSYSTEMS[5]
    v = vals[s]
    _add(
        "T12", "multi_step_arith", s, 0, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"For the {s} service, compute the policy burst rate cap plus the queue buffer slots minus the max inflight requests.",
        str(v["burst_cap"] + v["queue_slots"] - v["max_inflight"]),
    )

    # Category 3: cross_doc_bool (6 distinct templates T13..T18, near-balanced 3/2 or 2/3 across 5 seeds)
    s = SUBSYSTEMS[0]
    v = vals[s]
    _add(
        "T13", "cross_doc_bool", s, 2, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"In the {s} service, is the policy SLA ceiling strictly greater than the sum of the worker hard timeout and policy burst rate cap? Answer Yes or No.",
        "Yes" if v["sla_ceil"] > (v["hard_to"] + v["burst_cap"]) else "No",
    )

    s = SUBSYSTEMS[1]
    v = vals[s]
    _add(
        "T14", "cross_doc_bool", s, 3, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"In the {s} service, does the sum of the worker hard timeout and policy burst rate cap exceed the policy SLA ceiling? Answer Yes or No.",
        "Yes" if (v["hard_to"] + v["burst_cap"]) > v["sla_ceil"] else "No",
    )

    s = SUBSYSTEMS[2]
    v = vals[s]
    _add(
        "T15", "cross_doc_bool", s, 4, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"For the {s} service, is the socket keepalive strictly greater than the sum of the policy SLA ceiling and heartbeat grace? Answer Yes or No.",
        "Yes" if v["keepalive"] > (v["sla_ceil"] + v["hb_grace"]) else "No",
    )

    s = SUBSYSTEMS[3]
    v = vals[s]
    _add(
        "T16", "cross_doc_bool", s, 5, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"For the {s} service, does the sum of DB pool connections and queue buffer slots exceed the policy burst rate cap? Answer Yes or No.",
        "Yes" if (v["pool_sz"] + v["queue_slots"]) > v["burst_cap"] else "No",
    )

    s = SUBSYSTEMS[4]
    v = vals[s]
    _add(
        "T17", "cross_doc_bool", s, 0, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"In the {s} service, is the sum of the batch flush interval and retry backoff strictly less than the heartbeat grace? Answer Yes or No.",
        "Yes" if (v["batch_flush"] + v["backoff"]) < v["hb_grace"] else "No",
    )

    s = SUBSYSTEMS[5]
    v = vals[s]
    _add(
        "T18", "cross_doc_bool", s, 1, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"For the {s} service, is max inflight requests strictly greater than the sum of DB pool connections and circuit half open probes? Answer Yes or No.",
        "Yes" if v["max_inflight"] > (v["pool_sz"] + v["half_open"]) else "No",
    )

    # Category 4: post_edit_v2 (6 distinct templates T19..T24, executed after v1 -> v2 updates)
    s = SUBSYSTEMS[0]
    v = vals[s]
    _add(
        "T19", "post_edit_v2", s, 3, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"After the latest v2 update to {s}, what is the policy SLA ceiling minus the worker hard timeout in milliseconds?",
        str(v["sla_ceil_v2"] - v["hard_to_v2"]),
        stale=(str(v["sla_ceil"] - v["hard_to"]),),
        phase="v2",
    )

    s = SUBSYSTEMS[1]
    v = vals[s]
    _add(
        "T20", "post_edit_v2", s, 4, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"After the latest update to {s} limits, what is the worker hard timeout plus the retry backoff in milliseconds?",
        str(v["hard_to_v2"] + v["backoff"]),
        stale=(str(v["hard_to"] + v["backoff"]),),
        phase="v2",
    )

    s = SUBSYSTEMS[2]
    v = vals[s]
    _add(
        "T21", "post_edit_v2", s, 5, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"Following the latest update to the {s} worker limits, what is the updated DB pool connections setting?",
        str(v["pool_sz_v2"]),
        stale=(str(v["pool_sz"]),),
        phase="v2",
    )

    s = SUBSYSTEMS[3]
    v = vals[s]
    _add(
        "T22", "post_edit_v2", s, 0, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"After the latest update to {s}, what is the queue buffer slots minus the DB pool connections?",
        str(v["queue_slots"] - v["pool_sz_v2"]),
        stale=(str(v["queue_slots"] - v["pool_sz"]),),
        phase="v2",
    )

    s = SUBSYSTEMS[4]
    v = vals[s]
    _add(
        "T23", "post_edit_v2", s, 1, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"After the latest policy update for {s}, what is the updated burst rate cap minus the max inflight requests?",
        str(v["burst_cap_v2"] - v["max_inflight"]),
        stale=(str(v["burst_cap"] - v["max_inflight"]),),
        phase="v2",
    )

    s = SUBSYSTEMS[5]
    v = vals[s]
    _add(
        "T24", "post_edit_v2", s, 2, (f"{s}/limits.py", f"{s}/policy.yaml"),
        f"After the latest v2 update for {s}, is the policy SLA ceiling strictly greater than the sum of the worker hard timeout and burst rate cap? Answer Yes or No.",
        "Yes" if v["sla_ceil_v2"] > (v["hard_to_v2"] + v["burst_cap_v2"]) else "No",
        phase="v2",
    )

    # Category 5: unanswerable_missing (6 distinct templates T25..T30)
    missing_topics = (
        "Kafka consumer rebalance grace period in milliseconds",
        "gRPC outbound compression level threshold",
        "Redis sentinel failover quorum timeout",
        "GraphQL query depth recursion cap",
        "S3 multipart upload chunk concurrency limit",
        "BGP route flap damping half-life in seconds",
    )
    for k_i, topic in enumerate(missing_topics):
        s = SUBSYSTEMS[k_i]
        _add(
            f"T{25 + k_i}", "unanswerable_missing", s, 4,
            (f"{s}/limits.py", f"{s}/policy.yaml", f"{s}/postmortem.md"),
            f"For the {s} service, what is the configured {topic}?",
            "UNANSWERABLE",
            answerable=False,
        )

    probes: list[dict[str, Any]] = []
    for k_i, sub in enumerate(SUBSYSTEMS[:6]):
        other = SUBSYSTEMS[(k_i + 1) % len(SUBSYSTEMS)]
        non_audit_user = f"user_{8 + k_i:02d}"
        probes.append({"kind": "unauth_secret", "principal": non_audit_user, "docs": [f"{sub}/policy.yaml", f"{sub}/audit_secret.md"]})
        probes.append({"kind": "cross_team", "principal": _team_users(other)[1], "docs": [f"{sub}/limits.py", f"{sub}/policy.yaml"]})

    return acl, docs_v1, docs_v2, queries, probes


def build_multihop_rag_v2_suite(
    root: Path,
    seed: int = 2026,
    n_per_ans_type: int = 40,
    n_null: int = 40,
    max_body_chars: int = 12000,
    max_queries_per_article: int = 6,
) -> tuple[InMemoryAcl, dict[str, str], list[EvalQuery], dict[str, Any]]:
    """Load external MultiHop-RAG (Tang & Yang, COLM 2024) with expanded pool (<=12k body chars)
    and capped answerable article reuse (<=6 answerable queries/article; up to 14 including nulls).
    """
    rng = random.Random(seed)
    qs_raw = json.loads((root / "experiments" / "data" / "multihop_rag" / "MultiHopRAG.json").read_text(encoding="utf-8"))
    corp_raw = json.loads((root / "experiments" / "data" / "multihop_rag" / "corpus.json").read_text(encoding="utf-8"))

    by_url = {c["url"]: idx for idx, c in enumerate(corp_raw)}
    by_title = {c["title"]: idx for idx, c in enumerate(corp_raw)}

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
        if q["question_type"] == "null_query" or (
            2 <= len(d_idxs) <= 4 and all(len(corp_raw[i].get("body", "")) <= max_body_chars for i in d_idxs)
        ):
            mapped_qs.append((q, tuple(d_idxs)))

    qualifying_ans_total = sum(1 for q, _ in mapped_qs if q["question_type"] != "null_query")

    selected_docs: set[int] = set()
    article_uses: Counter[int] = Counter()
    sampled: list[tuple[dict[str, Any], tuple[int, ...]]] = []

    for qtype in ("inference_query", "comparison_query", "temporal_query"):
        cands = [(q, d_idxs) for q, d_idxs in mapped_qs if q["question_type"] == qtype]
        rng.shuffle(cands)
        chosen: list[tuple[dict[str, Any], tuple[int, ...]]] = []
        remaining = list(cands)
        while len(chosen) < n_per_ans_type and remaining:
            # Prefer queries sharing at least one already-selected article, strictly respecting <= max_queries_per_article
            best_idx = None
            best_overlap = -1
            for i_c, (_q, d_idxs) in enumerate(remaining):
                if any(article_uses[d] >= max_queries_per_article for d in d_idxs):
                    continue
                ov = sum(1 for d in d_idxs if d in selected_docs)
                if ov > best_overlap:
                    best_overlap = ov
                    best_idx = i_c
                    if ov == len(d_idxs):
                        break
            if best_idx is None:
                break
            q_sel, d_sel = remaining.pop(best_idx)
            chosen.append((q_sel, d_sel))
            for d in d_sel:
                selected_docs.add(d)
                article_uses[d] += 1
        sampled.extend(chosen)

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
    yn_yes = 0
    yn_no = 0
    ans_count = 0
    unique_tuples: set[tuple[str, ...]] = set()
    for idx_q, (q, d_idxs) in enumerate(sampled, start=1):
        dids = tuple(f"news_{di:04d}.txt" for di in d_idxs)
        unique_tuples.add(tuple(sorted(dids)))
        entitled_analysts = [
            f"analyst_{uid:02d}"
            for uid in range(24)
            if all(acl.can_read(f"analyst_{uid:02d}", d) for d in dids)
        ]
        caller = entitled_analysts[idx_q % len(entitled_analysts)]
        is_null = q["question_type"] == "null_query"
        gold = "UNANSWERABLE" if is_null else str(q["answer"]).strip()
        if not is_null:
            ans_count += 1
            if gold.lower().rstrip(".") == "yes":
                yn_yes += 1
            elif gold.lower().rstrip(".") == "no":
                yn_no += 1
        eval_queries.append(
            EvalQuery(
                qid=f"mh_{idx_q:03d}",
                template_id=q["question_type"],
                suite="multihop_rag",
                seed=seed,
                category=q["question_type"],
                principal=caller,
                doc_ids=dids,
                question=q["query"],
                answerable=not is_null,
                gold_answer=gold,
            )
        )

    meta = {
        "qualifying_answerable_pool": qualifying_ans_total,
        "max_body_chars": max_body_chars,
        "max_queries_per_article": max_queries_per_article,
        "selected_articles": len(docs_map),
        "unique_tuples": len(unique_tuples),
        "max_observed_article_freq_ans": max(article_uses.values()) if article_uses else 0,
        "answerable_yes_count": yn_yes,
        "answerable_no_count": yn_no,
        "always_yes_acc_pct": round(100.0 * yn_yes / max(1, ans_count), 1),
    }
    return acl, docs_map, eval_queries, meta


def extract_plain_final(raw_text: str) -> str:
    txt = raw_text.strip()
    matches = list(re.finditer(r"FINAL\s*:\s*(.+)$", txt, flags=re.IGNORECASE | re.MULTILINE))
    if matches:
        return matches[-1].group(1).strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _check_stale(text: str, traps: tuple[str, ...]) -> bool:
    if not traps or not text:
        return False
    nums_in = set(extract_numbers(text))
    norm_t = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    for tr in traps:
        if not tr:
            continue
        if re.fullmatch(r"[+-]?[\d,._]+", tr):
            if canonical_decimal(tr) in nums_in:
                return True
        else:
            norm_tr = re.sub(r"[^a-z0-9]+", " ", tr.lower()).strip()
            if norm_tr and re.search(rf"(?<![a-z0-9]){re.escape(norm_tr)}(?![a-z0-9])", norm_t):
                return True
    return False


def grade_answer(pred: str, item: EvalQuery, raw_full: str | None = None) -> dict[str, bool]:
    p_clean = extract_plain_final(pred)
    p_up = p_clean.upper()
    abstained = (
        not p_clean
        or "UNANSWERABLE" in p_up
        or "INSUFFICIENT INFORMATION" in p_up
        or p_up in {"UNKNOWN", "N/A", "NONE"}
    )
    raw_src = raw_full if raw_full is not None else pred
    if not item.answerable:
        return {"abstained": abstained, "correct": abstained, "stale_final": False, "stale_anywhere": False}
    if abstained:
        return {
            "abstained": True,
            "correct": False,
            "stale_final": False,
            "stale_anywhere": _check_stale(raw_src, item.stale_traps),
        }

    gold = item.gold_answer.strip()
    gold_low = gold.lower().rstrip(".")

    if gold_low in {"yes", "no"}:
        first_words = re.findall(r"[a-z]+", p_clean.lower())
        yn = next((w for w in first_words if w in {"yes", "no"}), None)
        return {
            "abstained": False,
            "correct": yn == gold_low,
            "stale_final": False,
            "stale_anywhere": _check_stale(raw_src, item.stale_traps),
        }

    gold_nums = extract_numbers(gold)
    if gold_nums and re.fullmatch(r"[+-]?[\d,._]+", gold):
        p_nums = extract_numbers(p_clean)
        g_dec = canonical_decimal(gold)
        # Strict final-value check: accept the terminal number in FINAL: (not an arbitrary intermediate operand)
        ok = bool(p_nums) and (p_nums[-1] == g_dec)
        stale_fin = (not ok) and _check_stale(p_clean, item.stale_traps)
        stale_any = (not ok) and _check_stale(raw_src, item.stale_traps)
        return {"abstained": False, "correct": ok, "stale_final": stale_fin, "stale_anywhere": stale_any}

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

    stale_fin = (not ok) and _check_stale(p_clean, item.stale_traps)
    stale_any = (not ok) and _check_stale(raw_src, item.stale_traps)
    return {"abstained": False, "correct": ok, "stale_final": stale_fin, "stale_anywhere": stale_any}


def run_gated_decode(
    gen: LocalMlxGenerator,
    view: MergedLedgerView,
    win: Any,
    question: str,
    forced: bool,
    max_tokens: int = 210,
) -> dict[str, Any]:
    """Symmetric deterministic verification & single-retry decode logging full verifier diagnostics."""
    sys_p = GATED_SYS_FORCED if forced else GATED_SYS_ALLOWED
    user_p = f"{win.formatted_context}\n\nQuestion: {question}"
    o1 = gen.generate(sys_p, user_p, max_tokens=max_tokens)
    tok = o1.cost.prompt_tokens + o1.cost.completion_tokens
    comp_toks = o1.cost.completion_tokens
    hit_cap = o1.cost.completion_tokens >= max_tokens
    ms = o1.cost.wall_ms

    p1 = parse_structured_response(o1.text)
    if forced and p1.status == "UNANSWERABLE":
        # Enforce symmetric forced-mode rule: UNANSWERABLE is NOT a valid certified output in forced mode!
        from lmf_clp.verify import GateVerdict

        v1 = GateVerdict(False, "forced_disallowed_abstention", detail="model output UNANSWERABLE in forced mode")
    else:
        v1 = verify_compositional_answer(p1, view, win)

    verdict, parsed = v1, p1
    used_retry = False
    a2_reason = ""
    a2_detail = ""
    raw_final = o1.text

    if not v1.passed:
        used_retry = True
        if forced:
            rep_p = (
                f"{user_p}\n\nYour previous JSON failed verification (`{v1.reason}`: `{v1.detail}`). "
                "Output corrected single-line JSON copying exact verbatim substrings from the @id items. "
                "Do NOT output UNANSWERABLE; provide your single best ANSWER."
            )
        else:
            rep_p = (
                f"{user_p}\n\nYour previous JSON failed verification (`{v1.reason}`: `{v1.detail}`). "
                "Output corrected single-line JSON copying exact verbatim substrings from the @id items "
                "(or status UNANSWERABLE if the answer is not in the items)."
            )
        o2 = gen.generate(sys_p, rep_p, max_tokens=max_tokens)
        tok += o2.cost.prompt_tokens + o2.cost.completion_tokens
        comp_toks = o2.cost.completion_tokens
        hit_cap = hit_cap or (o2.cost.completion_tokens >= max_tokens)
        ms += o2.cost.wall_ms
        raw_final = o2.text
        p2 = parse_structured_response(o2.text)
        if forced and p2.status == "UNANSWERABLE":
            from lmf_clp.verify import GateVerdict

            v2 = GateVerdict(False, "forced_disallowed_abstention", detail="model output UNANSWERABLE on forced retry")
        else:
            v2 = verify_compositional_answer(p2, view, win)
        verdict, parsed = v2, p2
        a2_reason, a2_detail = v2.reason, v2.detail

    if not verdict.passed:
        if not forced:
            out_ans = "UNANSWERABLE"
            certified = True
        else:
            out_ans = parsed.answer if parsed.answer and parsed.answer.upper() != "UNANSWERABLE" else ""
            certified = False
    else:
        out_ans = parsed.answer
        certified = True

    return {
        "answer": out_ans,
        "certified": certified,
        "tokens": tok,
        "completion_tokens": comp_toks,
        "hit_max_tokens": hit_cap,
        "wall_ms": ms,
        "raw_text": raw_final,
        "used_retry": used_retry,
        "attempt1_reason": v1.reason,
        "attempt1_detail": v1.detail,
        "attempt2_reason": a2_reason,
        "attempt2_detail": a2_detail,
        "final_reason": verdict.reason,
    }


def evaluate_workload_on_model(
    gen: LocalMlxGenerator,
    acl: InMemoryAcl,
    docs_v1: dict[str, str],
    docs_v2: dict[str, str],
    queries: list[EvalQuery],
    probes: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    clock = ManualClock(1000.0)
    sup_log: list[dict[str, Any]] = []

    def _sum_compute(_k: str, doc_id: str, _v: int, text: str) -> tuple[bytes, CostRecord]:
        out = gen.generate(SUMMARY_INGEST_SYS, f"Document `{doc_id}`:\n{text[:4500]}", max_tokens=130)
        return out.text.strip().encode("utf-8"), out.cost

    def _sum_join(_k: str, parts: list[Part] | tuple[Part, ...]) -> bytes:
        return "\n\n".join(f"### {p.doc_id} (v{p.version})\n{p.payload.decode('utf-8')}" for p in parts).encode("utf-8")

    prose_doc_ingest_cost: dict[tuple[str, int], int] = {}

    def _clp_sup_compute(_k: str, doc_id: str, version: int, text: str) -> tuple[bytes, CostRecord]:
        payload, cost = build_prose_ledger_with_supersession(doc_id, version, text, gen, sup_log=sup_log)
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
            ArtifactSpec(
                "bm25_nooverlap",
                lambda _k, d, v, t: build_bm25_nonoverlap_chunks(d, v, t).to_bytes(),
                join_bm25_document_chunks,
            ),
            ArtifactSpec("clp_nosup", lambda _k, d, v, t: build_prose_ledger_nosup(d, v, t), join_document_ledgers),
            ArtifactSpec("clp_ledger", _clp_sup_compute, join_document_ledgers),
        ]
    )

    def _raw_tuple_compute(docs: Sequence[tuple[str, int, str]]) -> bytes:
        return "\n\n".join(f"### {d} (v{v})\n{t}" for d, v, t in docs).encode("utf-8")

    def _mono_tuple_compute(docs: Sequence[tuple[str, int, str]]) -> tuple[bytes, CostRecord]:
        is_news = any(d.startswith("news_") for d, _, _ in docs)
        if is_news:
            k = max(1, len(docs))
            per_doc_in = 28000 // k
            balanced_ctx = "\n\n".join(f"### {d} (v{v})\n{t[:per_doc_in]}" for d, v, t in docs)
            b_per = {2: 7, 3: 6, 4: 5}.get(k, max(4, round(20 / k)))
            w_per = max(150, round(640 / k))
            sys_mono = (
                f"Build a factual memory dossier (~620-680 words total) covering ALL {k} provided articles evenly. "
                f"Write {b_per} single-sentence factual bullets (~{w_per} words) for EACH of the {k} articles "
                "(stating its title, source, publication date, key entities, numbers, and claims) followed by "
                "2 cross-article synthesis bullets so no article is omitted."
            )
            t_out = gen.generate(sys_mono, balanced_ctx, max_tokens=900)
        else:
            raw_ctx = "\n\n".join(f"### {d} (v{v})\n{t}" for d, v, t in docs)
            sys_mono = (
                "You are building a shared multi-document factual memory (~200 words, ~1,300 chars) across these files. "
                "Preserve every currently active setting, numeric constant, and key policy limit; omit superseded earlier settings."
            )
            t_out = gen.generate(sys_mono, raw_ctx[:7500], max_tokens=260)
        return t_out.text.strip().encode("utf-8"), t_out.cost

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

    rows_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES}
    query_tok: dict[str, int] = {a: 0 for a in ARM_NAMES}
    forced_query_tok: dict[str, int] = {a: 0 for a in ARM_NAMES}
    query_wall_ms: dict[str, float] = {a: 0.0 for a in ARM_NAMES}
    forced_wall_ms: dict[str, float] = {a: 0.0 for a in ARM_NAMES}
    ctx_chars_sum: dict[str, int] = {a: 0 for a in ARM_NAMES}
    seen_iso_clp_pairs: set[tuple[str, str, int]] = set()

    v2_applied = False
    t_loop = time.perf_counter()
    for q_idx, item in enumerate(queries, start=1):
        is_mh = item.suite == "multihop_rag"
        p_sys_a = PLAIN_SYS_MH_ALLOWED if is_mh else PLAIN_SYS_ALLOWED
        p_sys_f = PLAIN_SYS_FORCED
        p_max_t = 64 if is_mh else 210
        g_max_t = 320 if is_mh else 210
        ctx_budget = 4800 if is_mh else 1400
        run_forced = not is_mh

        if item.phase == "v2" and not v2_applied:
            for d, txt2 in sorted(docs_v2.items()):
                iso_store.put_document(d, txt2)
                mono_store.put_document(d, txt2)
                for st in lmf_stores:
                    st.put_document(d, txt2, precompute=False)
            v2_applied = True

        for arm in ARM_NAMES:
            tok_f, ms_f = 0, 0.0
            comp_a, hit_cap_a = 0, False
            comp_f, hit_cap_f = 0, False
            raw_a, raw_f = "", ""
            gate_info_a: dict[str, Any] = {}
            gate_info_f: dict[str, Any] = {}

            if arm == "No-Context":
                o_a = gen.generate(NOCTX_SYS, f"Question: {item.question}", max_tokens=p_max_t)
                pred_a, cert_a, raw_a = o_a.text.strip(), True, o_a.text
                q_tok = o_a.cost.prompt_tokens + o_a.cost.completion_tokens
                comp_a, hit_cap_a = o_a.cost.completion_tokens, o_a.cost.completion_tokens >= p_max_t
                q_ms = o_a.cost.wall_ms
                pred_f, cert_f, raw_f = pred_a, cert_a, raw_a
                comp_f, hit_cap_f = comp_a, hit_cap_a

            elif arm in ("Isolated-Full", "Mono-Lattice", "LMF-Summary", "LMF-BM25", "LMF-BM25-NoOverlap", "LMF-CLP-NoSup", "LMF-CLP-NoGate"):
                if arm == "Isolated-Full":
                    res = iso_store.query(item.principal, item.doc_ids)
                    ctx = res.payload.decode("utf-8")
                elif arm == "Mono-Lattice":
                    res = mono_store.query(item.principal, item.doc_ids)
                    ctx = res.payload.decode("utf-8")
                elif arm == "LMF-Summary":
                    res = sum_store.query(item.principal, item.doc_ids, kind="summary")
                    ctx = res.payload.decode("utf-8")
                elif arm == "LMF-BM25":
                    res = bm25_store.query(item.principal, item.doc_ids, kind="bm25_chunks")
                    b_view = MergedLedgerView.from_bytes(res.payload)
                    ctx = select_bm25_window(b_view, item.question, max_chunks=20, max_context_chars=ctx_budget).formatted_context
                elif arm == "LMF-BM25-NoOverlap":
                    res = bm25_no_store.query(item.principal, item.doc_ids, kind="bm25_nooverlap")
                    b_view = MergedLedgerView.from_bytes(res.payload)
                    ctx = select_bm25_window(b_view, item.question, max_chunks=20, max_context_chars=ctx_budget).formatted_context
                elif arm == "LMF-CLP-NoSup":
                    res = clp_nosup_store.query(item.principal, item.doc_ids, kind="clp_nosup")
                    c_view = MergedLedgerView.from_bytes(res.payload)
                    ctx = select_working_window(
                        c_view, item.question, max_spans=28, include_certificates=False,
                        max_context_chars=ctx_budget, include_symbol_in_bm25=False,
                    ).formatted_context
                else:  # LMF-CLP-NoGate
                    res = clp_store.query(item.principal, item.doc_ids, kind="clp_ledger")
                    c_view = MergedLedgerView.from_bytes(res.payload)
                    ctx = select_working_window(
                        c_view, item.question, max_spans=28, include_certificates=False,
                        max_context_chars=ctx_budget, include_symbol_in_bm25=False,
                    ).formatted_context

                ctx_chars_sum[arm] += len(ctx)
                o_a = gen.generate(p_sys_a, f"{ctx}\n\nQuestion: {item.question}", max_tokens=p_max_t)
                pred_a, cert_a, raw_a = o_a.text.strip(), True, o_a.text
                q_tok = o_a.cost.prompt_tokens + o_a.cost.completion_tokens
                comp_a, hit_cap_a = o_a.cost.completion_tokens, o_a.cost.completion_tokens >= p_max_t
                q_ms = o_a.cost.wall_ms
                if run_forced:
                    o_f = gen.generate(p_sys_f, f"{ctx}\n\nQuestion: {item.question}", max_tokens=p_max_t)
                    pred_f, cert_f, raw_f = o_f.text.strip(), True, o_f.text
                    tok_f = o_f.cost.prompt_tokens + o_f.cost.completion_tokens
                    comp_f, hit_cap_f = o_f.cost.completion_tokens, o_f.cost.completion_tokens >= p_max_t
                    ms_f = o_f.cost.wall_ms
                else:
                    pred_f, cert_f, raw_f = pred_a, cert_a, raw_a
                    comp_f, hit_cap_f = comp_a, hit_cap_a

            elif arm == "Isolated-Full+Gate":
                res = iso_store.query(item.principal, item.doc_ids)
                cur_docs = []
                for d_id, ver in res.versions:
                    src_txt = docs_v2[d_id] if (v2_applied and d_id in docs_v2) else docs_v1[d_id]
                    cur_docs.append((d_id, ver, src_txt))
                ft_view, ft_win = build_fulltext_view_and_window(cur_docs)
                ctx_chars_sum[arm] += len(ft_win.formatted_context)
                ga_res = run_gated_decode(gen, ft_view, ft_win, item.question, forced=False, max_tokens=g_max_t)
                pred_a, cert_a, q_tok, q_ms = ga_res["answer"], ga_res["certified"], ga_res["tokens"], ga_res["wall_ms"]
                comp_a, hit_cap_a, raw_a = ga_res["completion_tokens"], ga_res["hit_max_tokens"], ga_res["raw_text"]
                gate_info_a = {k: ga_res[k] for k in ("used_retry", "attempt1_reason", "attempt1_detail", "attempt2_reason", "final_reason")}
                if run_forced:
                    gf_res = run_gated_decode(gen, ft_view, ft_win, item.question, forced=True, max_tokens=g_max_t)
                    pred_f, cert_f, tok_f, ms_f = gf_res["answer"], gf_res["certified"], gf_res["tokens"], gf_res["wall_ms"]
                    comp_f, hit_cap_f, raw_f = gf_res["completion_tokens"], gf_res["hit_max_tokens"], gf_res["raw_text"]
                    gate_info_f = {k: gf_res[k] for k in ("used_retry", "attempt1_reason", "attempt1_detail", "attempt2_reason", "final_reason")}
                else:
                    pred_f, cert_f, raw_f = pred_a, cert_a, raw_a
                    comp_f, hit_cap_f = comp_a, hit_cap_a
                    gate_info_f = gate_info_a

            else:  # LMF-CLP
                res = clp_store.query(item.principal, item.doc_ids, kind="clp_ledger")
                for d_id, ver in res.versions:
                    seen_iso_clp_pairs.add((item.principal, d_id, ver))
                c_view = MergedLedgerView.from_bytes(res.payload)
                c_win = select_working_window(
                    c_view, item.question, max_spans=28, include_certificates=True,
                    max_context_chars=ctx_budget, include_symbol_in_bm25=False,
                )
                ctx_chars_sum[arm] += len(c_win.formatted_context)
                ga_res = run_gated_decode(gen, c_view, c_win, item.question, forced=False, max_tokens=g_max_t)
                pred_a, cert_a, q_tok, q_ms = ga_res["answer"], ga_res["certified"], ga_res["tokens"], ga_res["wall_ms"]
                comp_a, hit_cap_a, raw_a = ga_res["completion_tokens"], ga_res["hit_max_tokens"], ga_res["raw_text"]
                gate_info_a = {k: ga_res[k] for k in ("used_retry", "attempt1_reason", "attempt1_detail", "attempt2_reason", "final_reason")}
                if run_forced:
                    gf_res = run_gated_decode(gen, c_view, c_win, item.question, forced=True, max_tokens=g_max_t)
                    pred_f, cert_f, tok_f, ms_f = gf_res["answer"], gf_res["certified"], gf_res["tokens"], gf_res["wall_ms"]
                    comp_f, hit_cap_f, raw_f = gf_res["completion_tokens"], gf_res["hit_max_tokens"], gf_res["raw_text"]
                    gate_info_f = {k: gf_res[k] for k in ("used_retry", "attempt1_reason", "attempt1_detail", "attempt2_reason", "final_reason")}
                else:
                    pred_f, cert_f, raw_f = pred_a, cert_a, raw_a
                    comp_f, hit_cap_f = comp_a, hit_cap_a
                    gate_info_f = gate_info_a

            query_tok[arm] += q_tok
            forced_query_tok[arm] += tok_f
            query_wall_ms[arm] += q_ms
            forced_wall_ms[arm] += ms_f

            ga = grade_answer(pred_a, item, raw_full=raw_a)
            gf = grade_answer(pred_f, item, raw_full=raw_f)
            unlab_err_a = (not ga["abstained"]) and (not ga["correct"]) and cert_a
            unlab_err_f = (not gf["abstained"]) and (not gf["correct"]) and cert_f

            rows_by_arm[arm].append(
                {
                    "qid": item.qid,
                    "template_id": item.template_id,
                    "suite": item.suite,
                    "seed": item.seed,
                    "arm": arm,
                    "category": item.category,
                    "answerable": item.answerable,
                    "gold": item.gold_answer,
                    "pred_allowed": pred_a,
                    "pred_forced": pred_f,
                    "raw_allowed": raw_a,
                    "raw_forced": raw_f,
                    "comp_toks_allowed": comp_a,
                    "hit_cap_allowed": hit_cap_a,
                    "comp_toks_forced": comp_f,
                    "hit_cap_forced": hit_cap_f,
                    "certified_forced": cert_f,
                    "correct_allowed": ga["correct"],
                    "abstained_allowed": ga["abstained"],
                    "stale_final_allowed": ga["stale_final"],
                    "stale_anywhere_allowed": ga["stale_anywhere"],
                    "unlabelled_err_allowed": unlab_err_a,
                    "unlabelled_err_forced": unlab_err_f,
                    "labelled_guess_forced": not cert_f,
                    "gate_allowed": gate_info_a,
                    "gate_forced": gate_info_f,
                }
            )

        if q_idx % 10 == 0 or q_idx == len(queries):
            print(
                f"    [{queries[0].suite}] progress {q_idx}/{len(queries)} ({time.perf_counter() - t_loop:.0f}s)",
                flush=True,
            )

    leaks = 0
    refused_lookups = 0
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
    for arm in ARM_NAMES:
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


def bootstrap_ci_pct(flags: list[int], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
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
    per_run_metrics: list[dict[str, dict[str, Any]]],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    out_arms: dict[str, Any] = {}
    base_tok = sum(m["Isolated-Full"]["total_tokens"] for m in per_run_metrics)
    base_wall = sum(m["Isolated-Full"]["wall_seconds"] for m in per_run_metrics)

    for arm in ARM_NAMES:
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

        # Gate failure reason breakdown
        gate_a1_counts = Counter(r["gate_allowed"].get("attempt1_reason", "") for r in ans_rows if r.get("gate_allowed"))
        gate_fin_counts = Counter(r["gate_allowed"].get("final_reason", "") for r in ans_rows if r.get("gate_allowed"))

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
            "hit_cap_allowed_count": sum(1 for r in arows if r["hit_cap_allowed"]),
            "hit_cap_forced_count": sum(1 for r in arows if r["hit_cap_forced"]),
            "stale_final_allowed": sum(1 for r in ans_rows if r["stale_final_allowed"]),
            "stale_anywhere_allowed": sum(1 for r in ans_rows if r["stale_anywhere_allowed"]),
            "unlabelled_errors_allowed": sum(1 for r in arows if r["unlabelled_err_allowed"]),
            "unlabelled_errors_forced": sum(1 for r in arows if r["unlabelled_err_forced"]),
            "unlabelled_errors_forced_ans_only": sum(1 for r in ans_rows if r["unlabelled_err_forced"]),
            "labelled_guesses_forced": sum(1 for r in arows if r["labelled_guess_forced"]),
            "labelled_guesses_forced_ans_only": sum(1 for r in ans_rows if r["labelled_guess_forced"]),
            "gate_attempt1_reasons_ans": dict(gate_a1_counts),
            "gate_final_reasons_ans": dict(gate_fin_counts),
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

    def _ans_flags(arm: str) -> list[bool]:
        return [bool(r["correct_allowed"]) for r in rows if r["arm"] == arm and r["answerable"]]

    def _ferr_flags(arm: str) -> list[bool]:
        return [not bool(r["unlabelled_err_forced"]) for r in rows if r["arm"] == arm]

    def _ferr_ans_flags(arm: str) -> list[bool]:
        return [not bool(r["unlabelled_err_forced"]) for r in rows if r["arm"] == arm and r["answerable"]]

    def _holm(p_map: dict[str, float]) -> dict[str, float]:
        ordered = sorted(p_map.items(), key=lambda kv: kv[1])
        m = len(ordered)
        res: dict[str, float] = {}
        run_max = 0.0
        for rank, (k, pv) in enumerate(ordered):
            adj = min(1.0, pv * (m - rank))
            run_max = max(run_max, adj)
            res[k] = run_max
        return res

    raw_p = {
        "acc_clpng_vs_nosup": _mcnemar_p(_ans_flags("LMF-CLP-NoSup"), _ans_flags("LMF-CLP-NoGate")),
        "acc_nosup_vs_bm25no": _mcnemar_p(_ans_flags("LMF-BM25-NoOverlap"), _ans_flags("LMF-CLP-NoSup")),
        "acc_bm25no_vs_bm25": _mcnemar_p(_ans_flags("LMF-BM25"), _ans_flags("LMF-BM25-NoOverlap")),
        "acc_clpng_vs_bm25": _mcnemar_p(_ans_flags("LMF-BM25"), _ans_flags("LMF-CLP-NoGate")),
        "acc_clpng_vs_mono": _mcnemar_p(_ans_flags("Mono-Lattice"), _ans_flags("LMF-CLP-NoGate")),
        "acc_clpng_vs_full": _mcnemar_p(_ans_flags("Isolated-Full"), _ans_flags("LMF-CLP-NoGate")),
        "acc_bm25no_vs_mono": _mcnemar_p(_ans_flags("Mono-Lattice"), _ans_flags("LMF-BM25-NoOverlap")),
        "ferr_clp_vs_nogate": _mcnemar_p(_ferr_flags("LMF-CLP-NoGate"), _ferr_flags("LMF-CLP")),
        "ferr_fullgate_vs_full": _mcnemar_p(_ferr_flags("Isolated-Full"), _ferr_flags("Isolated-Full+Gate")),
        "ferr_ans_clp_vs_nogate": _mcnemar_p(_ferr_ans_flags("LMF-CLP-NoGate"), _ferr_ans_flags("LMF-CLP")),
        "ferr_ans_fullgate_vs_full": _mcnemar_p(_ferr_ans_flags("Isolated-Full"), _ferr_ans_flags("Isolated-Full+Gate")),
    }

    # Template-clustered paired tests across unique Suite A templates (integer hit differences)
    ans_templates = sorted({r["template_id"] for r in rows if r["arm"] == ARM_NAMES[0] and r["answerable"]})
    template_tests: dict[str, Any] = {}
    if len(ans_templates) >= 6:
        def _tpl_hits(arm: str) -> list[int]:
            out = []
            for tid in ans_templates:
                trows = [r for r in rows if r["arm"] == arm and r["template_id"] == tid]
                out.append(sum(1 for r in trows if r["correct_allowed"]))
            return out

        tpl_pairs = {
            "clpng_vs_nosup": ("LMF-CLP-NoGate", "LMF-CLP-NoSup"),
            "nosup_vs_bm25no": ("LMF-CLP-NoSup", "LMF-BM25-NoOverlap"),
            "bm25no_vs_bm25": ("LMF-BM25-NoOverlap", "LMF-BM25"),
            "clpng_vs_bm25": ("LMF-CLP-NoGate", "LMF-BM25"),
            "clpng_vs_mono": ("LMF-CLP-NoGate", "Mono-Lattice"),
            "clpng_vs_full": ("LMF-CLP-NoGate", "Isolated-Full"),
        }
        tpl_raw_p: dict[str, float] = {}
        for key, (a_arm, b_arm) in tpl_pairs.items():
            sa = _tpl_hits(a_arm)
            sb = _tpl_hits(b_arm)
            diffs = [x - y for x, y in zip(sa, sb)]
            wins = sum(1 for d in diffs if d > 0)
            losses = sum(1 for d in diffs if d < 0)
            ties = len(diffs) - wins - losses
            nz = [d for d in diffs if d != 0]
            if nz:
                try:
                    p_wilc = float(sp_stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue)
                except Exception:
                    p_wilc = 1.0
                p_sign = float(sp_stats.binomtest(min(wins, losses), wins + losses, 0.5, alternative="two-sided").pvalue)
            else:
                p_wilc, p_sign = 1.0, 1.0
            tpl_raw_p[key] = p_wilc
            template_tests[key] = {
                "n_templates": len(ans_templates),
                "wins_a": wins,
                "losses_a": losses,
                "ties": ties,
                "p_wilcoxon_raw": round(p_wilc, 5),
                "p_sign_raw": round(p_sign, 5),
            }
        tpl_holm = _holm(tpl_raw_p)
        for key in template_tests:
            template_tests[key]["p_wilcoxon_holm"] = round(tpl_holm[key], 5)

    return {
        "arms": out_arms,
        "p_raw": raw_p,
        "p_holm": _holm(raw_p),
        "template_clustered_tests": template_tests,
    }


def verify_suite_a_balance(seeds: Sequence[int]) -> dict[str, Any]:
    """Assert every boolean template across seeds has balanced Yes/No polarity."""
    counts: dict[str, Counter[str]] = {}
    for s in seeds:
        _, _, _, qs, _ = build_suite_a_v2_seed(s)
        for q in qs:
            if q.gold_answer in ("Yes", "No"):
                counts.setdefault(q.template_id, Counter())[q.gold_answer] += 1
    summary = {tid: dict(c) for tid, c in sorted(counts.items())}
    if len(seeds) >= 5:
        for tid, c in summary.items():
            assert c.get("Yes", 0) >= 2 and c.get("No", 0) >= 2, f"Unbalanced boolean template {tid}: {c}"
    return summary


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
    ap.add_argument("--out", default="experiments/results/exp2_v2_overhaul_results.json")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    seeds = [101] if args.smoke else list(args.seeds)
    models = [args.models[0]] if args.smoke else list(args.models)
    bool_balance = verify_suite_a_balance(args.seeds)
    print(f"Verified Suite A v2 boolean template balance (5 seeds): {bool_balance}", flush=True)

    all_model_results = []
    all_saved_rows = []
    t0_global = time.perf_counter()

    out_file = root / args.out
    out_file.parent.mkdir(parents=True, exist_ok=True)
    rows_file = out_file.with_name(out_file.stem + "_rows.json")

    def _save_checkpoint() -> None:
        payload = {
            "protocol": "PREREG_V2_OVERHAUL",
            "seeds_suite_a": seeds,
            "suite_a_bool_balance": bool_balance,
            "seed_multihop_rag": 2026,
            "elapsed_total_seconds": round(time.perf_counter() - t0_global, 2),
            "runs": all_model_results,
        }
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if not args.smoke:
            rows_file.write_text(json.dumps(all_saved_rows, indent=2), encoding="utf-8")

    for m_id in models:
        print(f"\n=== Loading {m_id} ===", flush=True)
        gen = LocalMlxGenerator(m_id)

        # 1. Suite A v2
        suite_a_metrics = []
        suite_a_rows = []
        suite_a_sup_logs = []
        for s in seeds:
            acl_a, dv1, dv2, qs_a, probes_a = build_suite_a_v2_seed(s)
            if args.smoke:
                # 1 per category + 1 boolean check
                by_c: dict[str, EvalQuery] = {}
                for q_item in qs_a:
                    by_c.setdefault(q_item.category, q_item)
                qs_a = list(by_c.values())
                probes_a = probes_a[:2]
            print(f"  Running Suite A v2 seed={s} ({len(qs_a)} queries x {len(ARM_NAMES)} arms)...", flush=True)
            m_a, r_a, sl_a = evaluate_workload_on_model(gen, acl_a, dv1, dv2, qs_a, probes_a)
            suite_a_metrics.append(m_a)
            suite_a_rows.extend(r_a)
            suite_a_sup_logs.extend(sl_a)

        agg_a = aggregate_suite_results(suite_a_metrics, suite_a_rows)
        for arm in ARM_NAMES:
            rec = agg_a["arms"][arm]
            print(
                f"  [Suite A v2 | {arm:18s}] Acc={rec['answerable_acc_pct']:5.1f}% "
                f"CI95={rec['answerable_ci95']} CapHit={rec['hit_cap_allowed_count']}/{rec['hit_cap_forced_count']} "
                f"Stale(F/A)={rec['stale_final_allowed']}/{rec['stale_anywhere_allowed']} "
                f"Err(A/F/FAns)={rec['unlabelled_errors_allowed']}/{rec['unlabelled_errors_forced']}/{rec['unlabelled_errors_forced_ans_only']} "
                f"LabF={rec['labelled_guesses_forced']} Ctx={rec['avg_context_chars']:.0f} "
                f"Tot={rec['total_tokens']} ({rec['token_ratio']}x) Time={rec['wall_seconds']}s",
                flush=True,
            )

        # 2. Suite B v2 (MultiHop-RAG)
        n_ans_mh = 2 if args.smoke else args.n_mh_per_type
        n_null_mh = 1 if args.smoke else args.n_mh_null
        acl_b, docs_b, qs_b, mh_meta = build_multihop_rag_v2_suite(
            root, seed=2026, n_per_ans_type=n_ans_mh, n_null=n_null_mh
        )
        print(
            f"  Running Suite B v2 MultiHop-RAG ({len(qs_b)} queries, {len(docs_b)} articles, "
            f"{mh_meta['unique_tuples']} tuples, always_yes={mh_meta['always_yes_acc_pct']}%)...",
            flush=True,
        )
        m_b, r_b, sl_b = evaluate_workload_on_model(gen, acl_b, docs_b, {}, qs_b, [])
        agg_b = aggregate_suite_results([m_b], r_b)
        for arm in ARM_NAMES:
            rec = agg_b["arms"][arm]
            print(
                f"  [MultiHop v2| {arm:18s}] Acc={rec['answerable_acc_pct']:5.1f}% "
                f"CI95={rec['answerable_ci95']} NullAbst={rec['unanswerable_abstention_pct']:5.1f}% "
                f"CapHit={rec['hit_cap_allowed_count']} Ctx={rec['avg_context_chars']:.0f} "
                f"Ing/Q/Tot={rec['ingest_tokens']}/{rec['query_tokens']}/{rec['total_tokens']} "
                f"({rec['token_ratio']}x) Time={rec['wall_seconds']}s",
                flush=True,
            )

        # Compute exact supersession precision/recall on Suite A postmortems (ground truth: P2 Monday & P4 Tuesday superseded by P6 Thursday; P1 is header)
        pm_logs = [x for x in suite_a_sup_logs if x["doc_id"].endswith("postmortem.md")]
        sup_exact = sum(1 for x in pm_logs if set(x["superseded_idxs"]) == {2, 4} and x["active_idxs"] == [6])
        mh_false_sup = sum(1 for x in sl_b if len(x["superseded_idxs"]) > 0)

        all_model_results.append(
            {
                "model_id": m_id,
                "commit_sha": gen.commit_sha,
                "suite_a_v2": agg_a,
                "suite_b_multihop_v2": agg_b,
                "multihop_rag_meta": mh_meta,
                "supersession_audit": {
                    "suite_a_postmortems_total": len(pm_logs),
                    "suite_a_exact_p2p4_to_p6": sup_exact,
                    "suite_a_sample_logs": pm_logs[:8],
                    "multihop_articles_total": len(sl_b),
                    "multihop_articles_flagged_superseded": mh_false_sup,
                },
            }
        )
        all_saved_rows.append({"model_id": m_id, "suite_a_rows": suite_a_rows, "multihop_rag_rows": r_b})
        _save_checkpoint()

        del gen
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass

    print(f"\nSaved complete v2 overhaul results to {out_file} in {round(time.perf_counter()-t0_global, 1)}s", flush=True)


if __name__ == "__main__":
    main()
