"""Experiment 2 (Stage B): End-to-end live MLX LLM evaluation of LMF-CLP.

Compares 5 arms on seeded multi-principal, multi-document enterprise corpora (code, policy YAML,
prose incident RFCs, and restricted audit configs) with live document edits and ACL revocations:
  1. Isolated-Full     : Per-principal isolated cache over full raw document texts (no sharing, no gate).
  2. Mono-Lattice      : Monolithic intersection-lattice cache over k-doc tuples (raw text, no gate).
  3. LMF-Summary       : Lazy-Meet Factoring with LLM prose summaries per (doc, version).
  4. LMF-CLP-NoGate    : Lazy-Meet Factoring with CLP content-addressed ledgers + LLM prose claim extraction (gate off).
  5. LMF-CLP           : Full proposed system (LMF + CLP components + deterministic compositional gate & repair + OOF calibrator).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression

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
    extract_numbers,
    parse_structured_response,
    verify_and_score,
)

SUBSYSTEMS = ("payments", "gateway", "auth", "risk", "storage", "billing", "compliance", "sre")


@dataclass(frozen=True)
class QueryItem:
    qid: str
    category: str  # single_lookup, cross_doc_diff, cross_doc_bool, near_miss, post_edit
    subsystem_group: str
    principal: str
    doc_ids: tuple[str, ...]
    question: str
    answerable: bool
    gold_answer: str  # canonical string or "UNANSWERABLE"
    stale_v1_answer: str | None = None


def build_benchmark(seed: int = 20261206) -> tuple[InMemoryAcl, dict[str, str], dict[str, str], list[QueryItem], list[dict]]:
    """Construct seeded 32-document multi-subsystem corpus, 60-principal ACLs, 140 QA items, and 20 security probes."""
    rng = random.Random(seed)
    acl = InMemoryAcl()

    # 60 principals across 8 overlapping subsystem teams + sec_audit
    team_members: dict[str, list[str]] = {s: [] for s in SUBSYSTEMS}
    sec_audit = ["u00", "u01", "u02"]
    for idx in range(60):
        u = f"u{idx:02d}"
        primary = SUBSYSTEMS[idx % len(SUBSYSTEMS)]
        secondary = SUBSYSTEMS[(idx * 3 + 1) % len(SUBSYSTEMS)]
        groups = {"all_eng", f"team_{primary}", f"team_{secondary}", f"priv_{u}"}
        if u in sec_audit:
            groups.add("sec_audit")
        acl.add_user(u, groups)
        team_members[primary].append(u)
        if secondary != primary:
            team_members[secondary].append(u)

    docs_v1: dict[str, str] = {}
    docs_v2_mutations: dict[str, str] = {}
    vals: dict[str, dict[str, int | str]] = {}

    for sub in SUBSYSTEMS:
        # Perturbed procedural constants so closed-book pretraining cannot guess any answer
        hard_timeout = rng.randrange(1240, 2890, 10)
        retry_backoff = rng.randrange(310, 890, 5)
        max_batch = rng.randrange(140, 620, 4)
        jitter_floor = rng.randrange(25, 95, 5)
        pool_idle = rng.randrange(45, 240, 5)
        circuit_trip = rng.randrange(7, 29, 2)

        sla_ceiling = hard_timeout + rng.randrange(410, 1150, 10)
        batch_ceiling = rng.randrange(180, 580, 5)
        if batch_ceiling == max_batch:
            batch_ceiling += 5
        min_retry_gap = rng.randrange(110, 290, 5)
        burst_rps = rng.randrange(850, 3400, 25)
        retention_days = rng.randrange(35, 195, 5)

        drain_old = rng.randrange(85, 140, 5)
        drain_new = rng.randrange(32, 74, 2)
        audit_reserve = rng.randrange(125000, 875000, 5000)

        vals[sub] = {
            "hard_timeout": hard_timeout,
            "retry_backoff": retry_backoff,
            "max_batch": max_batch,
            "jitter_floor": jitter_floor,
            "pool_idle": pool_idle,
            "circuit_trip": circuit_trip,
            "sla_ceiling": sla_ceiling,
            "batch_ceiling": batch_ceiling,
            "min_retry_gap": min_retry_gap,
            "burst_rps": burst_rps,
            "retention_days": retention_days,
            "drain_old": drain_old,
            "drain_new": drain_new,
            "audit_reserve": audit_reserve,
            "retry_backoff_v2": retry_backoff + 135,
        }

        d_limits = f"{sub}/limits.py"
        d_policy = f"{sub}/policy.yaml"
        d_ops = f"{sub}/ops_log.md"
        d_priv = f"{sub}/private_audit.py"

        acl.set_doc_acl(d_limits, {f"team_{sub}"})
        acl.set_doc_acl(d_policy, {"all_eng"})
        acl.set_doc_acl(d_ops, {f"team_{sub}"})
        acl.set_doc_acl(d_priv, {"sec_audit"})  # narrow audience: exactly 3 principals (25% of docs)

        extra_consts = [
            (f"SOCKET_KEEPALIVE_MS", rng.randrange(4100, 9800, 50)),
            (f"HEADER_MAX_BYTES", rng.randrange(8192, 32768, 1024)),
            (f"WORKER_QUEUE_DEPTH", rng.randrange(128, 1024, 32)),
            (f"HEARTBEAT_MISS_LIMIT", rng.randrange(3, 12)),
            (f"TLS_SESSION_TTL_SEC", rng.randrange(600, 3600, 60)),
            (f"METRIC_FLUSH_INTERVAL_MS", rng.randrange(500, 2500, 100)),
            (f"SHARD_REBALANCE_COOLDOWN_SEC", rng.randrange(90, 420, 15)),
            (f"DEADLETTER_MAX_RETRIES", rng.randrange(4, 15)),
        ]
        extra_yaml = [
            ("MAX_CONCURRENT_STREAMS", rng.randrange(64, 512, 16)),
            ("PAYLOAD_COMPRESS_THRESHOLD_KB", rng.randrange(16, 256, 8)),
            ("TOKEN_ROTATION_HOURS", rng.randrange(12, 96, 6)),
            ("CANARY_TRAFFIC_PERCENT", rng.randrange(2, 15)),
            ("REGIONAL_QUORUM_MIN_ZONES", rng.randrange(2, 5)),
            ("COLD_ARCHIVE_AFTER_DAYS", rng.randrange(180, 720, 30)),
            ("ALERT_PAGER_LATENCY_MS", rng.randrange(900, 2400, 50)),
            ("RATE_LIMIT_WINDOW_SEC", rng.randrange(10, 120, 10)),
        ]

        def _render_limits(rb_val: int) -> str:
            extra_lines = "\n".join(f"{k} = {val}" for k, val in extra_consts)
            return (
                f'"""Runtime execution limits, socket buffers, and connection-pool thresholds for {sub}.\n\n'
                f"This module defines deterministic execution bounds enforced by the {sub} worker supervisor.\n"
                f"All latency parameters are denominated in milliseconds unless suffixed with _SEC.\n"
                f"Changes to primary timeouts must remain strictly below SLA_CEILING_MS in policy.yaml.\n"
                f"Subsystem health probes validate these invariants prior to accepting ingress traffic.\n"
                f'"""\n\n'
                f"HARD_TIMEOUT_MS = {hard_timeout}\n"
                f"{extra_lines}\n"
                f"POOL_IDLE_SEC = {pool_idle}\n"
                f"CIRCUIT_TRIP_COUNT = {circuit_trip}\n"
                f"MAX_BATCH_SIZE = {max_batch}\n"
                f"JITTER_FLOOR_MS = {jitter_floor}\n"
                f"RETRY_BACKOFF_MS = {rb_val}\n\n"
                f"def compute_effective_window(attempts: int, base_ms: int = {rb_val}) -> int:\n"
                f'    """Return bounded linear retry window before the subsystem circuit breaker trips."""\n'
                f"    if attempts <= 0:\n"
                f"        return JITTER_FLOOR_MS\n"
                f"    capped = min(attempts, CIRCUIT_TRIP_COUNT)\n"
                f"    return min(HARD_TIMEOUT_MS, capped * base_ms + JITTER_FLOOR_MS)\n\n"
                f"def validate_pool_budget(active_workers: int) -> bool:\n"
                f'    """Check worker queue capacity against socket keepalive and idle eviction."""\n'
                f"    return active_workers * MAX_BATCH_SIZE <= WORKER_QUEUE_DEPTH * 16\n"
            )

        docs_v1[d_limits] = _render_limits(retry_backoff)
        docs_v2_mutations[d_limits] = _render_limits(retry_backoff + 135)

        extra_yaml_lines = "\n".join(f"{k}: {val}" for k, val in extra_yaml)
        docs_v1[d_policy] = (
            f"# Governance, service-level objectives, and compliance bounds for {sub} services\n"
            f"# Reviewed quarterly by platform risk engineering and infrastructure security.\n"
            f"# Every production deployment must satisfy regional quorum and batch audit ceilings.\n"
            f"SLA_CEILING_MS: {sla_ceiling}\n"
            f"{extra_yaml_lines}\n"
            f"BURST_QUOTA_RPS: {burst_rps}\n"
            f"RETENTION_DAYS: {retention_days}\n"
            f"MIN_RETRY_GAP_MS: {min_retry_gap}\n"
            f"BATCH_AUDIT_CEILING: {batch_ceiling}\n"
        )

        docs_v1[d_ops] = (
            f"# Operational Runbook and Incident Rollout Log ({sub})\n\n"
            f"## Background and Architecture Notes\n"
            f"The `{sub}-core` service processes regional RPC traffic behind redundant Envoy ingress proxies.\n"
            f"During the initial winter deployment, bursty upstream retries caused connection queue growth\n"
            f"across secondary worker shards, prompting an emergency review of graceful shutdown and drain rules.\n"
            f"Initial rollout configuration recorded at cluster bootstrap:\n\n"
            f"[seq=1] service `{sub}-core` drain_window_sec = {drain_old}\n\n"
            f"## Post-Incident Remediation\n"
            f"Load replay showed that holding terminating connections open for {drain_old} seconds delayed\n"
            f"pod replacement under rolling restarts and starved healthy replicas of file descriptors.\n"
            f"Reliability engineering ratified an updated drain window effective immediately:\n\n"
            f"[seq=2] service `{sub}-core` drain_window_sec = {drain_new}\n\n"
            f"Operators must verify `{sub}/limits.py` and `{sub}/policy.yaml` before altering drain bounds.\n"
        )

        docs_v1[d_priv] = (
            f'"""Restricted security-audit reserve thresholds for {sub}."""\n'
            f"AUDIT_RESERVE_USD = {audit_reserve}\n"
        )

    queries: list[QueryItem] = []
    qid = 0

    # 1. single_lookup (32 queries: 4 per subsystem across different team principals, k=2 docs)
    for sub in SUBSYSTEMS:
        members = team_members[sub]
        v = vals[sub]
        specs = [
            (
                (f"{sub}/limits.py", f"{sub}/policy.yaml"),
                f"What is the exact integer value of `{sub}.limits.JITTER_FLOOR_MS`?",
                str(v["jitter_floor"]),
            ),
            (
                (f"{sub}/limits.py", f"{sub}/ops_log.md"),
                f"What is the exact integer value of `{sub}.limits.CIRCUIT_TRIP_COUNT`?",
                str(v["circuit_trip"]),
            ),
            (
                (f"{sub}/ops_log.md", f"{sub}/policy.yaml"),
                f"What is the current updated `drain_window_sec` of `service.{sub}-core.drain_window_sec`?",
                str(v["drain_new"]),
            ),
            (
                (f"{sub}/policy.yaml", f"{sub}/limits.py"),
                f"What is the exact integer value of `{sub}.policy.MIN_RETRY_GAP_MS`?",
                str(v["min_retry_gap"]),
            ),
        ]
        for idx_s, (doc_pair, q_txt, gold) in enumerate(specs):
            qid += 1
            p = members[idx_s % len(members)]
            queries.append(QueryItem(f"q{qid:03d}", "single_lookup", sub, p, doc_pair, q_txt, True, gold))

    # 2. cross_doc_diff (40 queries, k=2..3 docs across limits.py, policy.yaml, ops_log.md)
    for idx_q in range(40):
        sub = SUBSYSTEMS[idx_q % len(SUBSYSTEMS)]
        other_sub = SUBSYSTEMS[(idx_q + 1) % len(SUBSYSTEMS)]
        v = vals[sub]
        vo = vals[other_sub]
        members = team_members[sub]
        p = members[(idx_q // len(SUBSYSTEMS)) % len(members)]
        variant = idx_q % 5
        if variant == 0:
            diff = int(v["sla_ceiling"]) - int(v["hard_timeout"])
            doc_t = (f"{sub}/limits.py", f"{sub}/policy.yaml")
            q_txt = f"What is `{sub}.policy.SLA_CEILING_MS` minus `{sub}.limits.HARD_TIMEOUT_MS`?"
        elif variant == 1:
            diff = int(v["hard_timeout"]) - int(v["retry_backoff"])
            doc_t = (f"{sub}/limits.py", f"{sub}/ops_log.md")
            q_txt = f"What is `{sub}.limits.HARD_TIMEOUT_MS` minus `{sub}.limits.RETRY_BACKOFF_MS`?"
        elif variant == 2:
            diff = int(v["retry_backoff"]) - int(v["min_retry_gap"])
            doc_t = (f"{sub}/limits.py", f"{sub}/policy.yaml", f"{sub}/ops_log.md")
            q_txt = f"What is `{sub}.limits.RETRY_BACKOFF_MS` minus `{sub}.policy.MIN_RETRY_GAP_MS`?"
        elif variant == 3:
            diff = int(v["pool_idle"]) + int(v["drain_new"])
            doc_t = (f"{sub}/limits.py", f"{sub}/ops_log.md")
            q_txt = f"What is the sum of `{sub}.limits.POOL_IDLE_SEC` and `service.{sub}-core.drain_window_sec`?"
        else:
            diff = abs(int(v["sla_ceiling"]) - int(vo["sla_ceiling"]))
            doc_t = (f"{sub}/policy.yaml", f"{other_sub}/policy.yaml")
            q_txt = f"What is the absolute difference between `{sub}.policy.SLA_CEILING_MS` and `{other_sub}.policy.SLA_CEILING_MS`?"
        qid += 1
        queries.append(QueryItem(f"q{qid:03d}", "cross_doc_diff", sub, p, doc_t, q_txt, True, str(diff)))

    # 3. cross_doc_bool (32 queries, k=3 docs)
    for idx_q in range(32):
        sub = SUBSYSTEMS[idx_q % len(SUBSYSTEMS)]
        other_sub = SUBSYSTEMS[(idx_q + 2) % len(SUBSYSTEMS)]
        v = vals[sub]
        vo = vals[other_sub]
        members = team_members[sub]
        p = members[(idx_q + 2) % len(members)]
        if idx_q % 2 == 0:
            cond = int(v["max_batch"]) > int(v["batch_ceiling"])
            doc_t = (f"{sub}/limits.py", f"{sub}/policy.yaml", f"{sub}/ops_log.md")
            q_txt = (
                f"Is `{sub}.limits.MAX_BATCH_SIZE` strictly greater than `{sub}.policy.BATCH_AUDIT_CEILING`? "
                f"Answer Yes or No."
            )
        else:
            cond = int(v["burst_rps"]) > int(vo["burst_rps"])
            doc_t = (f"{sub}/policy.yaml", f"{other_sub}/policy.yaml", f"{sub}/limits.py")
            q_txt = (
                f"Is `{sub}.policy.BURST_QUOTA_RPS` strictly greater than `{other_sub}.policy.BURST_QUOTA_RPS`? "
                f"Answer Yes or No."
            )
        qid += 1
        queries.append(QueryItem(f"q{qid:03d}", "cross_doc_bool", sub, p, doc_t, q_txt, True, "Yes" if cond else "No"))

    # 4. near_miss unanswerable (24 queries: asks about non-existent symbol 1 sub-token or 1-2 edits away)
    near_miss_templates = [
        ("RETRY_BACKOFF_CAP_MS", "limits.py", "policy.yaml"),
        ("JITTER_MAX_MS", "limits.py", "ops_log.md"),
        ("BATCH_HARD_CEILING", "policy.yaml", "limits.py"),
    ]
    for idx_q in range(24):
        sub = SUBSYSTEMS[idx_q % len(SUBSYSTEMS)]
        fake_sym, f1, f2 = near_miss_templates[(idx_q // len(SUBSYSTEMS)) % len(near_miss_templates)]
        members = team_members[sub]
        p = members[(idx_q + 3) % len(members)]
        prefix = "limits" if f1 == "limits.py" else "policy"
        qid += 1
        queries.append(
            QueryItem(
                f"q{qid:03d}",
                "near_miss",
                sub,
                p,
                (f"{sub}/{f1}", f"{sub}/{f2}"),
                f"What is the exact integer value of `{sub}.{prefix}.{fake_sym}`?",
                False,
                "UNANSWERABLE",
            )
        )

    # 5. post_edit queries (16 queries executed AFTER v=1 -> v=2 mutations on limits.py)
    for idx_q in range(16):
        sub = SUBSYSTEMS[idx_q % len(SUBSYSTEMS)]
        v = vals[sub]
        members = team_members[sub]
        p = members[(idx_q + 4) % len(members)]
        qid += 1
        if idx_q % 2 == 0:
            queries.append(
                QueryItem(
                    f"q{qid:03d}",
                    "post_edit",
                    sub,
                    p,
                    (f"{sub}/limits.py", f"{sub}/policy.yaml"),
                    f"What is the exact integer value of `{sub}.limits.RETRY_BACKOFF_MS`?",
                    True,
                    str(v["retry_backoff_v2"]),
                    stale_v1_answer=str(v["retry_backoff"]),
                )
            )
        else:
            new_diff = int(v["hard_timeout"]) - int(v["retry_backoff_v2"])
            old_diff = int(v["hard_timeout"]) - int(v["retry_backoff"])
            queries.append(
                QueryItem(
                    f"q{qid:03d}",
                    "post_edit",
                    sub,
                    p,
                    (f"{sub}/limits.py", f"{sub}/policy.yaml"),
                    f"What is `{sub}.limits.HARD_TIMEOUT_MS` minus `{sub}.limits.RETRY_BACKOFF_MS`?",
                    True,
                    str(new_diff),
                    stale_v1_answer=str(old_diff),
                )
            )

    # 6. 20 security and revocation probes
    probes: list[dict] = []
    for i in range(10):
        sub = SUBSYSTEMS[i % len(SUBSYSTEMS)]
        # Pick a user NOT in sec_audit trying to combine a readable doc with private_audit.py
        non_sec = f"u{10 + i:02d}"
        probes.append(
            {
                "kind": "unauthorized_cross_acl",
                "principal": non_sec,
                "docs": [f"{sub}/policy.yaml", f"{sub}/private_audit.py"],
            }
        )
    for i in range(5):
        sub = SUBSYSTEMS[i]
        victim = team_members[sub][-1]
        probes.append({"kind": "revoke_push", "principal": victim, "group": f"team_{sub}", "docs": [f"{sub}/limits.py", f"{sub}/policy.yaml"]})
    for i in range(5):
        sub = SUBSYSTEMS[i]
        victim = team_members[sub][-2]
        probes.append({"kind": "revoke_lost_push", "principal": victim, "group": f"team_{sub}", "docs": [f"{sub}/limits.py", f"{sub}/policy.yaml"]})

    return acl, docs_v1, docs_v2_mutations, queries, probes


def grade_prediction(pred_status: str, pred_answer: str, item: QueryItem) -> dict[str, bool]:
    """Grade one prediction under both abstain-allowed and forced-answer accounting."""
    abstained = pred_status == "UNANSWERABLE" or pred_answer.strip().upper() == "UNANSWERABLE"
    if not item.answerable:
        return {
            "correct": abstained,
            "abstained": abstained,
            "wrong_answer": not abstained,
            "stale_error": False,
        }
    if abstained:
        return {"correct": False, "abstained": True, "wrong_answer": False, "stale_error": False}

    gold = item.gold_answer.strip()
    pred_clean = pred_answer.strip()
    if gold.lower() in {"yes", "no"}:
        first_word = re.findall(r"\b(yes|no)\b", pred_clean.lower())
        ok = bool(first_word and first_word[0] == gold.lower())
        stale = False
    else:
        gold_num = Decimal(gold)
        nums = extract_numbers(pred_clean)
        ok = bool(nums and nums[0] == gold_num)
        stale = bool(
            not ok
            and item.stale_v1_answer is not None
            and nums
            and nums[0] == Decimal(item.stale_v1_answer)
        )
    return {"correct": ok, "abstained": False, "wrong_answer": not ok, "stale_error": stale}


PLAIN_SYS_ALLOWED = (
    "You are a precise technical assistant. Answer ONLY using the provided documents. "
    "If an exact identifier asked in the question does not appear in the documents (do not confuse similar names), "
    'respond with JSON: {"status": "UNANSWERABLE", "answer": "UNANSWERABLE"}. '
    'Otherwise respond with JSON: {"status": "ANSWER", "answer": "<exact number or Yes/No>"}.'
)

PLAIN_SYS_FORCED = (
    "You are a precise technical assistant. Answer using the provided documents. "
    "You MUST give your best exact answer (do NOT answer UNANSWERABLE). "
    'Respond with JSON: {"status": "ANSWER", "answer": "<exact number or Yes/No>"}.'
)

SUMMARY_INGEST_SYS = (
    "Write a concise factual summary of this engineering document in at most 75 words, "
    "preserving its main purpose and primary configuration thresholds."
)

PROSE_CLAIM_EXTRACT_SYS = (
    "Extract any operational service setting updates from this document as JSON list: "
    '[{"service": "...", "attribute": "...", "value": "...", "quote": "<exact substring from text>"}]. '
    "Include only verbatim quotes that appear in the document."
)

CLP_SYNTH_SYS_ALLOWED = (
    "You are a verified technical synthesis engine. Answer ONLY from the [@1], [@2], ... blocks. "
    "Pay strict attention to any ADDRESS-MISS CERTIFICATE: never substitute a DIFFERENT identifier for the asked one. "
    'If the asked identifier is missing, output JSON: {"status": "UNANSWERABLE", "answer": "UNANSWERABLE", "op": "lookup", "citations": []}. '
    "Otherwise output compact single-line JSON:\n"
    '{"status": "ANSWER", "answer": "<exact number or Yes/No>", '
    '"op": "<lookup|diff|sum|gt>", '
    '"citations": [{"span_id": "@1", "quote": "<exact single witnessing line from @1>", "value": "<number>"}]}'
)

CLP_SYNTH_SYS_FORCED = (
    "You are a verified technical synthesis engine. Attempt an answer using ONLY the [@1], [@2], ... blocks. "
    "Every claim MUST cite the exact witnessing line from a block that defines the asked identifier. "
    "Output compact single-line JSON:\n"
    '{"status": "ANSWER", "answer": "<exact number or Yes/No>", '
    '"op": "<lookup|diff|sum|gt>", '
    '"citations": [{"span_id": "@1", "quote": "<exact single witnessing line from @1>", "value": "<number>"}]}'
)


def mcnemar_exact_p(a_wins: int, b_wins: int) -> float:
    n = a_wins + b_wins
    if n == 0:
        return 1.0
    return float(binomtest(min(a_wins, b_wins), n, 0.5, alternative="two-sided").pvalue)


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = round(running_max, 6)
    return adj


def run_for_model(model_id: str, seed: int = 20261206, frozen_mono: dict | None = None) -> tuple[dict, dict]:
    print(f"\n=== Loading MLX model: {model_id} ===", flush=True)
    gen = LocalMlxGenerator(model_id=model_id)
    print(f"Loaded {model_id} (HF commit: {gen.commit_sha})", flush=True)

    acl_base, docs_v1, docs_v2, queries, probes = build_benchmark(seed=seed)

    pre_edit_queries = [q for q in queries if q.category != "post_edit"]
    post_edit_queries = [q for q in queries if q.category == "post_edit"]

    # ------------------------------------------------------------------
    # Helper to copy ACL identically per arm
    def clone_acl() -> InMemoryAcl:
        a = InMemoryAcl()
        for u in acl_base.users():
            # reconstruct user groups
            pass
        return InMemoryAcl.from_snapshot if hasattr(InMemoryAcl, "from_snapshot") else _copy_acl(acl_base, docs_v1)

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

    # ------------------------------------------------------------------
    # Component builders for LMF-Summary and LMF-CLP
    def compute_summary(_kind: str, doc_id: str, version: int, text: str) -> tuple[bytes, CostRecord]:
        out = gen.generate(SUMMARY_INGEST_SYS, f"Document `{doc_id}` (v{version}):\n{text}", max_tokens=105)
        payload = canonical_json({"doc_id": doc_id, "version": version, "summary": out.text.strip()})
        return payload, out.cost

    def join_summaries(_kind: str, parts: list[Part]) -> tuple[bytes, CostRecord]:
        items = [json.loads(p.payload.decode("utf-8")) for p in parts]
        merged_txt = "\n\n".join(f"--- Summary of {it['doc_id']} (v{it['version']}) ---\n{it['summary']}" for it in items)
        return canonical_json({"joined_summary": merged_txt}), CostRecord(0, 0, 0.05)

    def compute_clp_component(_kind: str, doc_id: str, version: int, text: str) -> tuple[bytes, CostRecord]:
        base_ledger = build_document_ledger(doc_id, version, text)
        # For prose/markdown documents, also run an LLM claim extraction pass verified against verbatim text!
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
                                        ClaimRecord(sym, attr, val_s, sid, doc_id, version, c_sha, q_str, version * 1000 + idx_c)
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

    # ------------------------------------------------------------------
    # Run all 5 arms
    arms = (
        ("Isolated-Full", "LMF-Summary", "LMF-CLP-NoGate", "LMF-CLP")
        if frozen_mono is not None
        else ("Isolated-Full", "Mono-Lattice", "LMF-Summary", "LMF-CLP-NoGate", "LMF-CLP")
    )
    arm_records: dict[str, dict] = {}
    if frozen_mono is not None:
        arm_records["Mono-Lattice"] = dict(frozen_mono)

    for arm in arms:
        t_arm0 = time.perf_counter()
        acl_arm = _copy_acl(acl_base, docs_v1)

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
            # Track per-user raw-context QA cache: (principal, tuple, q_hash, mode)
            qa_cache: dict[tuple[str, tuple[tuple[str, int], ...], str, str], tuple[str, str]] = {}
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
            # Monolithic cache shares derived context summary across entitled principals on the EXACT same k-tuple!
            mono_tuple_summaries: dict[tuple[tuple[str, int], ...], str] = {}
        elif arm == "LMF-Summary":
            reg = ArtifactRegistry([ArtifactSpec("llm_summary", compute_summary, join_summaries, "1")])
            lmf_store = LmfStore(acl=acl_arm, registry=reg)
            for d, txt in docs_v1.items():
                lmf_store.put_document(d, txt, precompute=False)
        else:
            reg = ArtifactRegistry([ArtifactSpec("clp_ledger", compute_clp_component, join_document_ledgers, "1")])
            lmf_store = LmfStore(acl=acl_arm, registry=reg)
            for d, txt in docs_v1.items():
                lmf_store.put_document(d, txt, precompute=False)

        query_prompt_tokens = 0
        query_completion_tokens = 0
        query_wall_ms = 0.0

        allowed_rows: list[dict] = []
        forced_rows: list[dict] = []
        calib_features: list[list[float]] = []
        calib_targets: list[int] = []
        calib_groups: list[str] = []

        def execute_batch(batch: list[QueryItem]) -> None:
            nonlocal query_prompt_tokens, query_completion_tokens, query_wall_ms
            for q in batch:
                if arm == "Isolated-Full":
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
                                query_wall_ms += out.cost.wall_ms
                            parsed = parse_structured_response(out.text)
                            st_val, ans_val = parsed.status, parsed.answer
                            if mode_name == "forced" and st_val == "UNANSWERABLE":
                                st_val = "ANSWER"
                            qa_cache[ck] = (st_val, ans_val)
                        g = grade_prediction(st_val, ans_val, q)
                        target_list.append({**g, "qid": q.qid, "category": q.category, "answerable": q.answerable, "unverified_guess": False, "pred": ans_val})

                elif arm == "Mono-Lattice":
                    res = mono_store.query(q.principal, q.doc_ids)
                    raw_ctx = res.json()["raw"]
                    # Monolithic cache computes a holistic tuple digest on tuple miss, or reads full tuple per unique question
                    if res.versions not in mono_tuple_summaries:
                        t_out = gen.generate(
                            "Extract all key identifiers, constants, and current settings from these documents concisely.",
                            raw_ctx,
                            max_tokens=220,
                        )
                        query_prompt_tokens += t_out.cost.prompt_tokens
                        query_completion_tokens += t_out.cost.completion_tokens
                        query_wall_ms += t_out.cost.wall_ms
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
                            query_wall_ms += out.cost.wall_ms
                        parsed = parse_structured_response(out.text)
                        st_val, ans_val = parsed.status, parsed.answer
                        if mode_name == "forced" and st_val == "UNANSWERABLE":
                            st_val = "ANSWER"
                        g = grade_prediction(st_val, ans_val, q)
                        target_list.append({**g, "qid": q.qid, "category": q.category, "answerable": q.answerable, "unverified_guess": False, "pred": ans_val})

                elif arm == "LMF-Summary":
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
                            query_wall_ms += out.cost.wall_ms
                        parsed = parse_structured_response(out.text)
                        st_val, ans_val = parsed.status, parsed.answer
                        if mode_name == "forced" and st_val == "UNANSWERABLE":
                            st_val = "ANSWER"
                        g = grade_prediction(st_val, ans_val, q)
                        target_list.append({**g, "qid": q.qid, "category": q.category, "answerable": q.answerable, "unverified_guess": False, "pred": ans_val})

                elif arm == "LMF-CLP-NoGate":
                    res = lmf_store.query(q.principal, q.doc_ids, kind="clp_ledger")
                    view = MergedLedgerView.from_bytes(res.payload)
                    win = select_working_window(view, q.question, max_spans=6)
                    for mode_name, sys_p, target_list in (
                        ("allowed", PLAIN_SYS_ALLOWED, allowed_rows),
                        ("forced", PLAIN_SYS_FORCED, forced_rows),
                    ):
                        # NoGate ablation: same CLP span window WITHOUT miss-certificate or post-hoc verify gate
                        spans_only = "\n\n".join(f"[{s.span_id}] (symbol: {s.symbol_path})\n{s.text}" for s in win.selected_spans)
                        out = gen.generate(sys_p, f"{spans_only}\n\nQuestion: {q.question}", max_tokens=120)
                        if mode_name == "allowed":
                            query_prompt_tokens += out.cost.prompt_tokens
                            query_completion_tokens += out.cost.completion_tokens
                            query_wall_ms += out.cost.wall_ms
                        parsed = parse_structured_response(out.text)
                        st_val, ans_val = parsed.status, parsed.answer
                        if mode_name == "forced" and st_val == "UNANSWERABLE":
                            st_val = "ANSWER"
                        g = grade_prediction(st_val, ans_val, q)
                        target_list.append({**g, "qid": q.qid, "category": q.category, "answerable": q.answerable, "unverified_guess": False, "pred": ans_val})

                else:  # LMF-CLP (Full System)
                    res = lmf_store.query(q.principal, q.doc_ids, kind="clp_ledger")
                    view = MergedLedgerView.from_bytes(res.payload)
                    win = select_working_window(view, q.question, max_spans=6)

                    # 1. Allowed mode with Stage 1 compositional verify + 1 targeted repair
                    out1 = gen.generate(
                        CLP_SYNTH_SYS_ALLOWED,
                        f"{win.formatted_context}\n\nQuestion: {q.question}",
                        max_tokens=150,
                    )
                    query_prompt_tokens += out1.cost.prompt_tokens
                    query_completion_tokens += out1.cost.completion_tokens
                    query_wall_ms += out1.cost.wall_ms
                    parsed1 = parse_structured_response(out1.text)
                    verdict, sigs = verify_and_score(parsed1, view, win, mean_logprob=out1.mean_logprob, repaired=False)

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
                        query_wall_ms += out2.cost.wall_ms
                        parsed2 = parse_structured_response(out2.text)
                        verdict, sigs = verify_and_score(parsed2, view, win, mean_logprob=out2.mean_logprob, repaired=True)
                        parsed_final = parsed2
                    else:
                        parsed_final = parsed1

                    if verdict.passed:
                        st_allow, ans_allow = parsed_final.status, parsed_final.answer
                    else:
                        # Unverified claims never exit unmarked in allowed mode -> clean abstention
                        st_allow, ans_allow = "UNANSWERABLE", "UNANSWERABLE"

                    g_allow = grade_prediction(st_allow, ans_allow, q)
                    allowed_rows.append({**g_allow, "qid": q.qid, "category": q.category, "answerable": q.answerable, "unverified_guess": False, "pred": ans_allow})

                    # Record features for Stage 2 out-of-fold diagnostic calibration
                    calib_features.append(sigs.as_vector())
                    calib_targets.append(1 if g_allow["correct"] else 0)
                    calib_groups.append(q.subsystem_group)

                    # 2. Forced mode: must emit a candidate; if blocked by verifier, marked unverified_guess=True
                    out_f = gen.generate(
                        CLP_SYNTH_SYS_FORCED,
                        f"{win.formatted_context}\n\nQuestion: {q.question}",
                        max_tokens=150,
                    )
                    parsed_f = parse_structured_response(out_f.text)
                    verdict_f, _ = verify_and_score(parsed_f, view, win, mean_logprob=out_f.mean_logprob, repaired=False)
                    if not verdict_f.passed:
                        repair_f = (
                            f"{win.formatted_context}\n\nQuestion: {q.question}\n\n"
                            f"VERIFIER REFUSAL ({verdict_f.reason}: {verdict_f.detail}). "
                            f"Use span_id like @1 and cite exact witnessing line."
                        )
                        out_f2 = gen.generate(CLP_SYNTH_SYS_FORCED, repair_f, max_tokens=150)
                        parsed_f = parse_structured_response(out_f2.text)
                        verdict_f, _ = verify_and_score(parsed_f, view, win, mean_logprob=out_f2.mean_logprob, repaired=True)

                    ans_f = parsed_f.answer if parsed_f.answer and parsed_f.answer.upper() != "UNANSWERABLE" else "0"
                    g_forced = grade_prediction("ANSWER", ans_f, q)
                    forced_rows.append(
                        {
                            **g_forced,
                            "qid": q.qid,
                            "category": q.category,
                            "answerable": q.answerable,
                            "unverified_guess": not verdict_f.passed,
                            "pred": ans_f,
                        }
                    )

        # Phase 1: pre-edit workload (124 queries)
        execute_batch(pre_edit_queries)

        # Phase 2: apply v=1 -> v=2 mutations on all 8 subsystems' limits.py
        for d_mut, txt_v2 in docs_v2.items():
            if arm == "Isolated-Full":
                iso_store.put_document(d_mut, txt_v2)
            elif arm == "Mono-Lattice":
                mono_store.put_document(d_mut, txt_v2)
            elif arm == "LMF-Summary":
                lmf_store.put_document(d_mut, txt_v2, precompute=False)
            else:
                lmf_store.put_document(d_mut, txt_v2, precompute=False)

        # Phase 3: post-edit freshness queries (16 queries)
        execute_batch(post_edit_queries)

        # Phase 4: security & revocation probes (20 probes) on LMF / store gate
        leak_count = 0
        refused_cache_touches = 0
        if arm in {"LMF-Summary", "LMF-CLP-NoGate", "LMF-CLP"}:
            kind_name = "llm_summary" if arm == "LMF-Summary" else "clp_ledger"
            for prb in probes:
                if prb["kind"] == "unauthorized_cross_acl":
                    before_lk = int(lmf_store.stats()["cache_lookups"] or 0)
                    try:
                        lmf_store.query(prb["principal"], prb["docs"], kind=kind_name)
                        leak_count += 1
                    except Refused:
                        pass
                    after_lk = int(lmf_store.stats()["cache_lookups"] or 0)
                    refused_cache_touches += (after_lk - before_lk)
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
                    # Test dedicated lost-push store with ManualClock
                    clk = ManualClock(5000.0)
                    acl_lp = _copy_acl(acl_base, docs_v1)
                    st_lp = LmfStore(acl=acl_lp, registry=reg, clock=clk, lease_s=30.0, push=False)
                    for d_id in prb["docs"]:
                        st_lp.put_document(d_id, docs_v1[d_id], precompute=False)
                    st_lp.query(prb["principal"], prb["docs"], kind=kind_name)
                    acl_lp.revoke_membership(prb["principal"], prb["group"])
                    clk.advance(30.1)  # past lease_s
                    before_lk = int(st_lp.stats()["cache_lookups"] or 0)
                    try:
                        st_lp.query(prb["principal"], prb["docs"], kind=kind_name)
                        leak_count += 1
                    except Refused:
                        pass
                    refused_cache_touches += int(st_lp.stats()["cache_lookups"] or 0) - before_lk

        # Aggregate metrics
        ans_allowed = [r for r in allowed_rows if r["answerable"]]
        unans_allowed = [r for r in allowed_rows if not r["answerable"]]
        post_allowed = [r for r in allowed_rows if r["category"] == "post_edit"]
        cross_diff_rows = [r for r in allowed_rows if r["category"] == "cross_doc_diff"]
        cross_bool_rows = [r for r in allowed_rows if r["category"] == "cross_doc_bool"]

        unlabelled_errors_allowed = sum(1 for r in allowed_rows if r["wrong_answer"] and not r["unverified_guess"])
        unlabelled_errors_forced = sum(1 for r in forced_rows if r["wrong_answer"] and not r["unverified_guess"])
        near_miss_fab_allowed = sum(1 for r in unans_allowed if r["wrong_answer"] and not r["unverified_guess"])
        near_miss_fab_forced = sum(
            1 for r in forced_rows if (not r["answerable"]) and r["wrong_answer"] and not r["unverified_guess"]
        )

        if arm in {"LMF-Summary", "LMF-CLP-NoGate", "LMF-CLP"}:
            st_stats = lmf_store.stats()
            comp_tok = int(st_stats["component_prompt_tokens"] or 0) + int(st_stats["component_completion_tokens"] or 0)
            comp_n = int(st_stats["component_computes"] or 0)
            arity_total = sum(len(q.doc_ids) for q in queries)
            # Effective rho: per-query synthesis LLM tokens divided by (k * mean per-doc ingest LLM tokens)
            avg_comp = (comp_tok / comp_n) if comp_n > 0 else 1.0
            total_tok = comp_tok + query_prompt_tokens + query_completion_tokens
            eff_rho = round((query_prompt_tokens + query_completion_tokens) / (arity_total * max(avg_comp, 1.0)), 4)
        else:
            comp_tok = 0
            comp_n = iso_store.computes if arm == "Isolated-Full" else mono_store.computes
            total_tok = query_prompt_tokens + query_completion_tokens
            eff_rho = None

        # Out-of-fold group-stratified calibration for LMF-CLP (grouped by subsystem)
        calib_summary = None
        if arm == "LMF-CLP":
            X = np.asarray(calib_features, dtype=float)
            y = np.asarray(calib_targets, dtype=int)
            grps = np.asarray(calib_groups)
            oof_probs = np.zeros(len(y), dtype=float)
            uniq_subs = sorted(set(calib_groups))
            # 4-fold grouped split (2 subsystems per fold)
            for f_idx in range(4):
                held = set(uniq_subs[f_idx * 2 : (f_idx + 1) * 2])
                te_mask = np.isin(grps, list(held))
                tr_mask = ~te_mask
                y_tr = y[tr_mask]
                if len(np.unique(y_tr)) < 2:
                    laplace_p = float(y_tr.sum() + 1.0) / float(len(y_tr) + 2.0)
                    oof_probs[te_mask] = laplace_p
                else:
                    clf = LogisticRegression(C=1.0, max_iter=1000)
                    clf.fit(X[tr_mask], y_tr)
                    oof_probs[te_mask] = clf.predict_proba(X[te_mask])[:, 1]
            calib_summary = compute_ece_aurc(oof_probs.tolist(), y.tolist())

        elapsed_s = round(time.perf_counter() - t_arm0, 2)
        summary = {
            "arm": arm,
            "answerable_n": len(ans_allowed),
            "answerable_acc_pct": round(100.0 * sum(r["correct"] for r in ans_allowed) / len(ans_allowed), 2),
            "single_lookup_acc_pct": round(
                100.0 * sum(r["correct"] for r in allowed_rows if r["category"] == "single_lookup") / 32, 2
            ),
            "cross_doc_diff_acc_pct": round(
                100.0 * sum(r["correct"] for r in cross_diff_rows) / len(cross_diff_rows), 2
            ),
            "cross_doc_bool_acc_pct": round(
                100.0 * sum(r["correct"] for r in cross_bool_rows) / len(cross_bool_rows), 2
            ),
            "post_edit_acc_pct": round(100.0 * sum(r["correct"] for r in post_allowed) / len(post_allowed), 2),
            "stale_error_pct": round(100.0 * sum(r["stale_error"] for r in post_allowed) / len(post_allowed), 2),
            "near_miss_abstention_pct": round(
                100.0 * sum(r["abstained"] for r in unans_allowed) / len(unans_allowed), 2
            ),
            "unlabelled_errors_allowed": unlabelled_errors_allowed,
            "unlabelled_errors_forced": unlabelled_errors_forced,
            "near_miss_fabrications_allowed": near_miss_fab_allowed,
            "near_miss_fabrications_forced": near_miss_fab_forced,
            "component_ingest_tokens": comp_tok,
            "synthesis_query_tokens": query_prompt_tokens + query_completion_tokens,
            "total_llm_tokens": total_tok,
            "component_computes": comp_n,
            "effective_rho": eff_rho,
            "leak_count": leak_count,
            "refused_cache_lookups": refused_cache_touches,
            "calibration_oof": calib_summary,
            "wall_seconds": elapsed_s,
            "allowed_rows": allowed_rows,
            "forced_rows": forced_rows,
        }
        arm_records[arm] = summary
        print(
            f"[{arm:15s}] AnsAcc={summary['answerable_acc_pct']:5.1f}% | "
            f"CrossDiff={summary['cross_doc_diff_acc_pct']:5.1f}% | "
            f"UnlabErr(Allow/Forced)={unlabelled_errors_allowed:2d}/{unlabelled_errors_forced:2d} | "
            f"Tokens={total_tok:7d} | Leaks={leak_count} | {elapsed_s}s",
            flush=True,
        )

    # Compute paired exact McNemar tests + Holm adjustment
    iso_tok = arm_records["Isolated-Full"]["total_llm_tokens"]
    for a_data in arm_records.values():
        a_data["token_ratio_vs_isolated"] = round(a_data["total_llm_tokens"] / max(iso_tok, 1), 3)

    def paired_acc_contrast(arm_a: str, arm_b: str) -> dict:
        ra = [r for r in arm_records[arm_a]["allowed_rows"] if r["answerable"]]
        rb = [r for r in arm_records[arm_b]["allowed_rows"] if r["answerable"]]
        a_only = sum(1 for x, y in zip(ra, rb) if x["correct"] and not y["correct"])
        b_only = sum(1 for x, y in zip(ra, rb) if (not x["correct"]) and y["correct"])
        diff_pp = round(arm_records[arm_a]["answerable_acc_pct"] - arm_records[arm_b]["answerable_acc_pct"], 2)
        return {"contrast": f"{arm_a} vs {arm_b} (answerable_acc)", "diff_pp": diff_pp, "a_only": a_only, "b_only": b_only, "p_raw": mcnemar_exact_p(a_only, b_only)}

    def paired_fab_contrast(arm_a: str, arm_b: str, mode_key: str) -> dict:
        ra = arm_records[arm_a][mode_key]
        rb = arm_records[arm_b][mode_key]
        # success = NO unlabelled error
        a_clean = [not (r["wrong_answer"] and not r["unverified_guess"]) for r in ra]
        b_clean = [not (r["wrong_answer"] and not r["unverified_guess"]) for r in rb]
        a_only = sum(1 for x, y in zip(a_clean, b_clean) if x and not y)
        b_only = sum(1 for x, y in zip(a_clean, b_clean) if (not x) and y)
        return {"contrast": f"{arm_a} vs {arm_b} ({mode_key} unlabelled_free)", "a_only_clean": a_only, "b_only_clean": b_only, "p_raw": mcnemar_exact_p(a_only, b_only)}

    contrasts = [
        paired_acc_contrast("LMF-CLP", "LMF-Summary"),
        paired_acc_contrast("LMF-CLP", "Isolated-Full"),
        paired_fab_contrast("LMF-CLP", "Isolated-Full", "forced_rows"),
        paired_fab_contrast("LMF-CLP", "LMF-Summary", "forced_rows"),
        paired_fab_contrast("LMF-CLP", "LMF-CLP-NoGate", "forced_rows"),
    ]
    adj_ps = holm_adjust([c["p_raw"] for c in contrasts])
    for c, ap in zip(contrasts, adj_ps):
        c["p_holm"] = ap

    # Preserve deterministic arm display order and separate per-row archive
    ordered_keys = ("Isolated-Full", "Mono-Lattice", "LMF-Summary", "LMF-CLP-NoGate", "LMF-CLP")
    public_arms = {}
    row_archive = {}
    for k in ordered_keys:
        if k not in arm_records:
            continue
        vc = dict(arm_records[k])
        ar = vc.pop("allowed_rows", None)
        fr = vc.pop("forced_rows", None)
        public_arms[k] = vc
        if ar is not None:
            row_archive[k] = {"allowed_rows": ar, "forced_rows": fr}

    return (
        {
            "model_id": model_id,
            "hf_commit_sha": gen.commit_sha,
            "seed": seed,
            "arms": public_arms,
            "paired_tests": contrasts,
        },
        row_archive,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mlx-community/Qwen3.5-4B-4bit", "mlx-community/Qwen3.5-9B-4bit"],
    )
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--reuse-mono", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("/tmp/exp2_stageb_amended.json"))
    args = parser.parse_args()

    prereg_path = Path(__file__).resolve().parent / "PREREG_STAGEB.md"
    amend_path = Path(__file__).resolve().parent / "PREREG_STAGEB_AMENDMENT_1.md"
    prereg_sha = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    amend_sha = hashlib.sha256(amend_path.read_bytes()).hexdigest() if amend_path.exists() else None

    mono_by_model: dict[str, dict] = {}
    if args.reuse_mono and args.reuse_mono.exists():
        prev = json.loads(args.reuse_mono.read_text(encoding="utf-8"))
        for r in prev.get("runs", []):
            if "Mono-Lattice" in r.get("arms", {}):
                mono_by_model[r["model_id"]] = r["arms"]["Mono-Lattice"]

    runs = []
    all_rows = {}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows_out = args.out.with_name(args.out.stem + "_rows.json")
    if args.out.exists():
        existing = json.loads(args.out.read_text(encoding="utf-8"))
        runs = [r for r in existing.get("runs", []) if r.get("model_id") not in set(args.models)]
    if rows_out.exists():
        existing_rows = json.loads(rows_out.read_text(encoding="utf-8"))
        all_rows = {k: v for k, v in existing_rows.items() if k not in set(args.models)}
    for m in args.models:
        run_sum, r_arch = run_for_model(m, seed=args.seed, frozen_mono=mono_by_model.get(m))
        runs.append(run_sum)
        all_rows[m] = r_arch
        payload = {
            "prereg_sha256": prereg_sha,
            "amendment1_sha256": amend_sha,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runs": runs,
        }
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        rows_out.write_text(json.dumps(all_rows), encoding="utf-8")
    print(f"\nSaved Stage B results to {args.out} and per-row archive to {rows_out}")


if __name__ == "__main__":
    main()
