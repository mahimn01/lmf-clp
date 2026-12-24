"""Security, lattice-dominance, freshness, and compositional-gate invariant tests."""

from __future__ import annotations

import random
import pytest

from lmf_clp import (
    ArtifactRegistry,
    ArtifactSpec,
    InMemoryAcl,
    LmfStore,
    Refused,
    build_document_ledger,
)
from lmf_clp.acl import ManualClock
from lmf_clp.ledger import MergedLedgerView, join_document_ledgers, select_working_window
from lmf_clp.verify import CitationItem, ParsedModelAnswer, verify_compositional_answer


def _ledger_spec() -> ArtifactRegistry:
    return ArtifactRegistry(
        [
            ArtifactSpec(
                kind="clp_ledger",
                compute=lambda _k, d, v, txt: build_document_ledger(d, v, txt).to_bytes(),
                join=join_document_ledgers,
                version="1",
            )
        ]
    )


def test_proposition1_group_cover_never_exceeds_intersection() -> None:
    rng = random.Random(20261206)
    for trial in range(100):
        acl = InMemoryAcl()
        groups = [f"g{i}" for i in range(8)]
        users = [f"u{i}" for i in range(40)]
        for u in users:
            chosen = rng.sample(groups, k=rng.randint(1, 4)) + [f"priv_{u}"]
            acl.add_user(u, chosen)
        docs = [f"d{j}.py" for j in range(12)]
        for d in docs:
            if rng.random() < 0.3:
                owner = rng.choice(users)
                acl.set_doc_acl(d, [f"priv_{owner}"])
            else:
                acl.set_doc_acl(d, rng.sample(groups, k=rng.randint(1, 3)))
        subset = rng.sample(docs, k=rng.randint(2, 5))
        meet = acl.intersection_audience(subset)
        cover = acl.group_cover_audience(subset)
        assert cover <= meet, f"trial {trial}: group cover violated soundness"


def test_proposition2_pre_cache_non_interference_and_zero_lookup_on_refusal() -> None:
    acl = InMemoryAcl()
    acl.add_user("alice", {"all", "exec"})
    acl.add_user("bob", {"all"})
    acl.set_doc_acl("public.py", {"all"})
    acl.set_doc_acl("secret.py", {"exec"})

    store = LmfStore(acl=acl, registry=_ledger_spec(), lease_s=30.0, expose_cache_status=True)
    store.put_document("public.py", "PUBLIC_LIMIT = 100\n", precompute=False)
    store.put_document("secret.py", "EXEC_RESERVE_USD = 950000\n", precompute=False)

    # Cold refusal for bob: zero cache lookups, zero computes
    with pytest.raises(Refused) as e_cold:
        store.query("bob", ["public.py", "secret.py"], kind="clp_ledger")
    s0 = store.stats()
    assert s0["cache_lookups"] == 0
    assert s0["component_computes"] == 0

    # Alice populates both component and composite caches
    res_alice = store.query("alice", ["public.py", "secret.py"], kind="clp_ledger")
    assert res_alice.source == "joined"
    lookups_after_alice = store.stats()["cache_lookups"]

    # Hot refusal for bob, plus unknown-doc refusal and deleted-doc refusal: identical error, zero new cache lookups
    for bad_query in (["public.py", "secret.py"], ["public.py", "nonexistent.py"]):
        with pytest.raises(Refused) as e_hot:
            store.query("bob", bad_query, kind="clp_ledger")
        assert str(e_hot.value) == str(e_cold.value) == "refused"
    assert store.stats()["cache_lookups"] == lookups_after_alice


def test_proposition2_push_vs_lost_push_lease_bound() -> None:
    # 1. With push enabled: immediate revocation, zero recomputation for remaining team members
    clock = ManualClock(1000.0)
    acl = InMemoryAcl()
    acl.add_user("alice", {"team"})
    acl.add_user("carol", {"team"})
    acl.set_doc_acl("spec.py", {"team"})
    acl.set_doc_acl("limits.py", {"team"})

    store_push = LmfStore(acl=acl, registry=_ledger_spec(), clock=clock, lease_s=30.0, push=True, expose_cache_status=True)
    store_push.put_document("spec.py", "MAX_BURST = 420\n", precompute=False)
    store_push.put_document("limits.py", "HARD_CAP = 500\n", precompute=False)

    store_push.query("alice", ["spec.py", "limits.py"], kind="clp_ledger")
    assert store_push.stats()["component_computes"] == 2

    # Revoke alice; she is refused immediately even at t+0.001s, while carol hits existing composite!
    acl.revoke_membership("alice", "team")
    clock.advance(0.001)
    with pytest.raises(Refused):
        store_push.query("alice", ["spec.py", "limits.py"], kind="clp_ledger")
    res_carol = store_push.query("carol", ["spec.py", "limits.py"], kind="clp_ledger")
    assert res_carol.source == "join-cache"
    assert store_push.stats()["component_computes"] == 2

    # 2. With push lost (push=False): staleness strictly bounded by lease_s = 30.0s
    clock2 = ManualClock(2000.0)
    acl2 = InMemoryAcl()
    acl2.add_user("dave", {"team"})
    acl2.set_doc_acl("spec.py", {"team"})
    store_nopush = LmfStore(acl=acl2, registry=_ledger_spec(), clock=clock2, lease_s=30.0, push=False)
    store_nopush.put_document("spec.py", "MAX_BURST = 420\n", precompute=False)

    store_nopush.query("dave", ["spec.py"], kind="clp_ledger")
    acl2.revoke_membership("dave", "team")

    clock2.advance(29.9)
    # Within lease window when push is lost: still served from lease
    store_nopush.query("dave", ["spec.py"], kind="clp_ledger")

    clock2.advance(0.2)  # t = 30.1s > lease_s
    with pytest.raises(Refused):
        store_nopush.query("dave", ["spec.py"], kind="clp_ledger")


def test_proposition3_version_purge_supersession_and_compositional_gate() -> None:
    acl = InMemoryAcl()
    acl.add_user("alice", {"eng"})
    acl.set_doc_acl("gateway.py", {"eng"})
    acl.set_doc_acl("retry.py", {"eng"})
    acl.set_doc_acl("ops_log.md", {"eng"})

    store = LmfStore(acl=acl, registry=_ledger_spec())
    store.put_document("gateway.py", "GATEWAY_TIMEOUT_MS = 1450\nGATEWAY_JITTER_MS = 85\n", precompute=False)
    store.put_document("retry.py", "MAX_RETRY_BACKOFF_MS = 920\n", precompute=False)
    store.put_document(
        "ops_log.md",
        "[seq=1] service `ledger-api` quorum_mode = two_phase\n[seq=2] service `ledger-api` quorum_mode = raft_strict\n",
        precompute=False,
    )

    res = store.query("alice", ["gateway.py", "retry.py", "ops_log.md"], kind="clp_ledger")
    view = MergedLedgerView.from_bytes(res.payload)

    # 1. Valid cross-document difference (1450 - 920 = 530) passes
    q_diff = "By how many milliseconds does `gateway.GATEWAY_TIMEOUT_MS` exceed `retry.MAX_RETRY_BACKOFF_MS`?"
    win_diff = select_working_window(view, q_diff)
    sp_gw = next(s for s in view.spans if s.symbol_path == "gateway.GATEWAY_TIMEOUT_MS")
    sp_rt = next(s for s in view.spans if s.symbol_path == "retry.MAX_RETRY_BACKOFF_MS")

    good_ans = ParsedModelAnswer(
        status="ANSWER",
        answer="530",
        op="diff",
        citations=(
            CitationItem(sp_gw.span_id, "gateway.GATEWAY_TIMEOUT_MS", "GATEWAY_TIMEOUT_MS = 1450", "1450"),
            CitationItem(sp_rt.span_id, "retry.MAX_RETRY_BACKOFF_MS", "MAX_RETRY_BACKOFF_MS = 920", "920"),
        ),
        raw_text="",
    )
    v_good = verify_compositional_answer(good_ans, view, win_diff)
    assert v_good.passed, v_good.reason

    # 2. Wrong arithmetic (520 instead of 530) is refused!
    bad_math = ParsedModelAnswer(
        status="ANSWER",
        answer="520",
        op="diff",
        citations=good_ans.citations,
        raw_text="",
    )
    assert not verify_compositional_answer(bad_math, view, win_diff).passed

    # 3. Near-miss confuser (`GATEWAY_JITTER_MS` cited when `GATEWAY_JITTER_MAX_MS` was asked) is refused!
    q_miss = "What is the value of `gateway.GATEWAY_JITTER_MAX_MS`?"
    win_miss = select_working_window(view, q_miss)
    assert win_miss.near_misses
    sp_jit = next(s for s in view.spans if s.symbol_path == "gateway.GATEWAY_JITTER_MS")
    confuser_ans = ParsedModelAnswer(
        status="ANSWER",
        answer="85",
        op="lookup",
        citations=(CitationItem(sp_jit.span_id, "gateway.GATEWAY_JITTER_MS", "GATEWAY_JITTER_MS = 85", "85"),),
        raw_text="",
    )
    v_conf = verify_compositional_answer(confuser_ans, view, win_miss)
    assert not v_conf.passed and v_conf.reason == "target_not_witnessed"

    # 4. Citing superseded [seq=1] span is refused as stale_superseded!
    old_span = next(s for s in view.spans if "two_phase" in s.text)
    q_ops = "What is the quorum_mode of `service.ledger-api.quorum_mode`?"
    win_ops = select_working_window(view, q_ops)
    stale_ans = ParsedModelAnswer(
        status="ANSWER",
        answer="two_phase",
        op="lookup",
        citations=(CitationItem(old_span.span_id, "service.ledger-api.quorum_mode", old_span.text, "two_phase"),),
        raw_text="",
    )
    v_stale = verify_compositional_answer(stale_ans, view, win_ops)
    assert not v_stale.passed and v_stale.reason == "stale_superseded"

    # 5. Editing retry.py purges stale composite and updates live span cleanly
    v2 = store.put_document("retry.py", "MAX_RETRY_BACKOFF_MS = 1100\n", precompute=False)
    assert v2 == 2
    assert store.stats()["stored_composites"] == 0


def test_scoped_pair_epochs_renew_under_unrelated_churn_and_isolated_control() -> None:
    clock = ManualClock(5000.0)
    acl = InMemoryAcl()
    acl.add_user("alice", {"team_a"})
    acl.add_user("bob", {"team_a"})
    for i in range(50):
        acl.add_user(f"other_{i}", {"team_b"})
    acl.set_doc_acl("doc_a.py", {"team_a"})
    acl.set_doc_acl("doc_b.py", {"team_b"})

    shared_store = LmfStore(acl=acl, registry=_ledger_spec(), clock=clock, lease_s=30.0, push=False)
    iso_store = LmfStore(
        acl=acl,
        registry=_ledger_spec(),
        clock=clock,
        lease_s=30.0,
        push=False,
        per_principal_isolation=True,
    )
    for st in (shared_store, iso_store):
        st.put_document("doc_a.py", "LIMIT_A = 42\n", precompute=False)
        st.put_document("doc_b.py", "LIMIT_B = 99\n", precompute=False)

    # Alice and Bob both read doc_a.py: shared_store computes 1 component, iso_store computes 2!
    shared_store.query("alice", ["doc_a.py"], kind="clp_ledger")
    shared_store.query("bob", ["doc_a.py"], kind="clp_ledger")
    iso_store.query("alice", ["doc_a.py"], kind="clp_ledger")
    iso_store.query("bob", ["doc_a.py"], kind="clp_ledger")
    assert shared_store.stats()["component_computes"] == 1
    assert iso_store.stats()["component_computes"] == 2

    # Trigger 50 unrelated ACL changes in team_b / doc_b.py while Alice's 30s lease expires!
    for i in range(50):
        acl.revoke_membership(f"other_{i}", "team_b")
    acl.set_doc_acl("doc_b.py", {"team_b", "extra_group"})
    clock.advance(31.0)

    # Alice's expired lease on doc_a.py STILL renews in O(1) via pair_epoch without full provider_checks!
    before_renewals = int(shared_store.stats()["lease_renewals"] or 0)
    before_checks = int(shared_store.stats()["provider_checks"] or 0)
    shared_store.query("alice", ["doc_a.py"], kind="clp_ledger")
    assert int(shared_store.stats()["lease_renewals"] or 0) == before_renewals + 1
    assert int(shared_store.stats()["provider_checks"] or 0) == before_checks

    # Now revoke Bob from team_a: after his lease expires, pair_epoch changes and refuses Bob!
    acl.revoke_membership("bob", "team_a")
    clock.advance(31.0)
    with pytest.raises(Refused):
        shared_store.query("bob", ["doc_a.py"], kind="clp_ledger")


def test_bm25_subtokenization_multi_operand_gate_and_fulltext_gate() -> None:
    from lmf_clp import (
        build_bm25_document_chunks,
        build_fulltext_view_and_window,
        join_bm25_document_chunks,
        select_bm25_window,
    )

    acl = InMemoryAcl()
    acl.add_user("alice", {"eng"})
    acl.set_doc_acl("payments/limits.py", {"eng"})
    acl.set_doc_acl("payments/policy.yaml", {"eng"})

    reg = ArtifactRegistry(
        [
            ArtifactSpec(
                kind="clp_ledger",
                compute=lambda _k, d, v, txt: build_document_ledger(d, v, txt).to_bytes(),
                join=join_document_ledgers,
            ),
            ArtifactSpec(
                kind="bm25_chunks",
                compute=lambda _k, d, v, txt: build_bm25_document_chunks(d, v, txt).to_bytes(),
                join=join_bm25_document_chunks,
            ),
        ]
    )
    st = LmfStore(acl=acl, registry=reg)
    st.put_document(
        "payments/limits.py",
        "HARD_TIMEOUT_MS = 1850\nRETRY_BACKOFF_MS = 120\nOTHER_UNUSED_CAP = 9999\n",
        precompute=False,
    )
    st.put_document("payments/policy.yaml", "SLA_CEILING_MS: 2600\n", precompute=False)

    # Plain-English query WITHOUT backticks retrieves UPPER_SNAKE_CASE spans in both CLP and BM25!
    plain_q = "In payments, compute SLA ceiling minus hard timeout plus retry backoff."
    clp_view = MergedLedgerView.from_bytes(
        st.query("alice", ["payments/limits.py", "payments/policy.yaml"], kind="clp_ledger").payload
    )
    clp_win = select_working_window(clp_view, plain_q, max_spans=4)
    assert any("SLA_CEILING_MS" in s.text for s in clp_win.selected_spans)
    assert any("HARD_TIMEOUT_MS" in s.text for s in clp_win.selected_spans)
    assert any("RETRY_BACKOFF_MS" in s.text for s in clp_win.selected_spans)

    bm25_view = MergedLedgerView.from_bytes(
        st.query("alice", ["payments/limits.py", "payments/policy.yaml"], kind="bm25_chunks").payload
    )
    bm25_win = select_bm25_window(bm25_view, plain_q, max_chunks=4)
    assert any("SLA_CEILING_MS" in s.text for s in bm25_win.selected_spans)

    # 3-operand arithmetic (2600 - 1850 + 120 = 870) passes over verbatim-quoted literals (also on FullText + Gate!)
    ft_view, ft_win = build_fulltext_view_and_window(
        [
            ("payments/limits.py", 1, "HARD_TIMEOUT_MS = 1850\nRETRY_BACKOFF_MS = 120\n"),
            ("payments/policy.yaml", 1, "SLA_CEILING_MS: 2600\n"),
        ]
    )
    good_3op = ParsedModelAnswer(
        status="ANSWER",
        answer="870",
        op="arith",
        citations=(
            CitationItem("@2", "", "SLA_CEILING_MS: 2600", "2600"),
            CitationItem("@1", "", "HARD_TIMEOUT_MS = 1850", "1850"),
            CitationItem("@1", "", "RETRY_BACKOFF_MS = 120", "120"),
        ),
        raw_text="",
        expr="2600 - 1850 + 120",
    )
    assert verify_compositional_answer(good_3op, ft_view, ft_win).passed

    # Sneaking an unquoted literal (50) into expr fails deterministically!
    bad_unquoted = ParsedModelAnswer(
        status="ANSWER",
        answer="920",
        op="arith",
        citations=good_3op.citations,
        raw_text="",
        expr="2600 - 1850 + 120 + 50",
    )
    v_bad = verify_compositional_answer(bad_unquoted, ft_view, ft_win)
    assert not v_bad.passed and v_bad.reason == "invalid_or_unquoted_expr"


def test_matched_context_budget_between_bm25_and_clp_windows() -> None:
    from lmf_clp import build_bm25_document_chunks, join_bm25_document_chunks, select_bm25_window
    from lmf_clp.store import Part

    paragraphs = [
        f"Paragraph {i} discusses subsystem latency telemetry, regional quorum routing, and batch worker throughput limits across cluster nodes."
        for i in range(1, 22)
    ]
    doc_txt = "Title: Regional Telemetry Report\nSource: Ops Desk | Category: systems\n\n" + "\n\n".join(paragraphs)
    b_part = Part("report.txt", 1, build_bm25_document_chunks("report.txt", 1, doc_txt).to_bytes())
    c_part = Part("report.txt", 1, build_document_ledger("report.txt", 1, doc_txt).to_bytes())
    b_view = MergedLedgerView.from_bytes(join_bm25_document_chunks("bm25", [b_part]))
    c_view = MergedLedgerView.from_bytes(join_document_ledgers("clp", [c_part]))

    budget = 1800
    b_win = select_bm25_window(b_view, "What are the regional quorum routing and batch worker throughput limits?", max_chunks=16, max_context_chars=budget)
    c_win = select_working_window(c_view, "What are the regional quorum routing and batch worker throughput limits?", max_spans=24, include_certificates=False, max_context_chars=budget)
    assert abs(len(b_win.formatted_context) - budget) <= 450
    assert abs(len(c_win.formatted_context) - budget) <= 300
    assert abs(len(b_win.formatted_context) - len(c_win.formatted_context)) <= 450


def test_default_hides_cache_status_and_three_op_bool_verifier_and_nonoverlap_bm25() -> None:
    from lmf_clp import build_bm25_nonoverlap_chunks, build_fulltext_view_and_window

    # 1. Default LmfStore hides cache-hit status from authorized callers
    acl = InMemoryAcl()
    acl.add_user("alice", {"eng"})
    acl.add_user("bob", {"eng"})
    acl.set_doc_acl("a.py", {"eng"})
    acl.set_doc_acl("b.py", {"eng"})
    st = LmfStore(acl=acl, registry=_ledger_spec(), lease_s=30.0)
    st.put_document("a.py", "X = 1\n", precompute=False)
    st.put_document("b.py", "Y = 2\n", precompute=False)
    r1 = st.query("alice", ["a.py", "b.py"], kind="clp_ledger")
    r2 = st.query("bob", ["a.py", "b.py"], kind="clp_ledger")
    assert r1.source is None and r2.source is None

    # 2. 3-operand boolean expr where a > b is True, but a > b + c is False, must PASS when answer is "No"
    ft_view, ft_win = build_fulltext_view_and_window(
        [
            ("svc/policy.yaml", 1, "SLA_CEILING_MS: 2500\nBURST_RATE_CAP: 800\n"),
            ("svc/limits.py", 1, "WORKER_HARD_TIMEOUT_MS = 1800\n"),
        ]
    )
    ans_3op_bool = ParsedModelAnswer(
        status="ANSWER",
        answer="No",
        op="gt",
        citations=(
            CitationItem("@1", "", "SLA_CEILING_MS: 2500", "2500"),
            CitationItem("@2", "", "WORKER_HARD_TIMEOUT_MS = 1800", "1800"),
            CitationItem("@1", "", "BURST_RATE_CAP: 800", "800"),
        ),
        raw_text="",
        expr="2500 > 1800 + 800",
    )
    v = verify_compositional_answer(ans_3op_bool, ft_view, ft_win)
    assert v.passed, f"Expected 3-operand boolean expr to pass, got {v.reason}: {v.detail}"

    # 3. Non-overlapping BM25 chunks never duplicate body lines
    txt = "Title: Market Update\nSource: Desk | Published: 2026-01-01\n\nLine1.\nLine2.\nLine3.\nLine4.\nLine5.\nLine6.\n"
    nc = build_bm25_nonoverlap_chunks("news_0001.txt", 1, txt, chunk_lines=3)
    assert len(nc.chunks) == 2
    assert "Line3." in nc.chunks[0].text and "Line3." not in nc.chunks[1].text
    assert "Line4." in nc.chunks[1].text and "Title: Market Update" in nc.chunks[0].text


def test_exp1_native_narrow_work_matches_raw_trace_fractions() -> None:
    """Regression guard: exported native M_mono(3) macros must match raw PR meet-audience fractions."""
    import json
    import re
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    raw_prs_p = root / "experiments" / "data" / "real_codeowners_prs.json"
    metrics_p = root / "paper" / "v3_metrics.tex"
    exp1_p = root / "experiments" / "results" / "exp1_codeowners_results.json"
    assert raw_prs_p.exists() and metrics_p.exists() and exp1_p.exists()

    sys.path.insert(0, str(root / "experiments"))
    import exp1_codeowners_trace as e1
    import exp1b_fixed_k_replay as e1b

    # envoy without the files of three teams whose members the repository does not list (867 of 1,039 with them)
    expected_fracs = {
        "vllm-project/vllm": (602, 657, "Vllm"),
        "envoyproxy/envoy": (514, 838, "Env"),
        "apache/airflow": (285, 635, "Air"),
        "kubernetes/kubernetes": (25, 706, "Kube"),
        "kubernetes-sigs/cluster-api": (0, 804, "Capi"),
        "knative/serving": (0, 562, "Knat"),
    }
    macros = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", metrics_p.read_text(encoding="utf-8")))
    exp1 = json.loads(exp1_p.read_text(encoding="utf-8"))
    exp1_by_key = {(r["repo"], r["mode"]): r for r in exp1["repositories"]}
    redone = json.loads((root / "experiments" / "results" / "exp1b_fixed_k.json").read_text(encoding="utf-8"))["whole_requests"]
    exp1_by_key |= {(r["repo"], r["mode"]): r for runs in redone.values() for r in runs}

    for spec in map(e1b.listed_members_only, json.loads(raw_prs_p.read_text(encoding="utf-8"))):
        repo = spec["repo"]
        is_co = spec["kind"] == "github_codeowners"
        mode = "github_codeowners_native" if is_co else "prow_owners_inherited"
        acl, _, _ = e1.build_acl_for_repo(spec, inherit_parents=(not is_co), codeowners_mode="native_last_match")
        all_u = acl.users()
        assert len(all_u) > 0, f"{repo}: acl.users() must be non-empty"
        narrow = 0
        total = 0
        for pr in spec["prs"]:
            ft = tuple(pr["files"][:15])
            if len(ft) < 2:
                continue
            meet = set.intersection(*(set(acl.audience(d, all_u)) for d in ft))
            total += len(ft)
            if len(meet) <= 3:
                narrow += len(ft)
        exp_n, exp_tot, tag = expected_fracs[repo]
        assert (narrow, total) == (exp_n, exp_tot), f"{repo}: got {narrow}/{total}, expected {exp_n}/{exp_tot}"
        pct_str = f"{100.0 * narrow / total:.1f}"
        assert macros[f"rp{tag}MonoW"] == pct_str, f"rp{tag}MonoW={macros[f'rp{tag}MonoW']} != {pct_str}"
        cdf5 = float(exp1_by_key[(repo, mode)]["cdf_mono_weighted_pct"]["5"])
        assert float(macros[f"rp{tag}MonoW"]) <= cdf5 + 0.06, f"{repo}: Mono@3 > Mono@5 ({cdf5})"


def test_envoy_leaves_out_teams_whose_members_are_not_public() -> None:
    """The author-only share under each reading of envoy's team lists, as an independent audit computed them."""
    import json
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "experiments"))
    import exp1b_fixed_k_replay as e1b

    envoy = next(s for s in json.loads((root / "experiments/data/real_codeowners_prs.json").read_text()) if s["repo"] == "envoyproxy/envoy")
    known = e1b.listed_members_only(envoy)
    kept = {f for pr in known["prs"] for f in pr["files"]}
    dropped = {f for pr in envoy["prs"] for f in pr["files"][:15]} - kept
    assert dropped and all(f.startswith(("changelogs/", "docs/", "api/", "compat/openssl/")) for f in dropped)
    saved = json.loads((root / "experiments/results/exp1b_fixed_k.json").read_text())["sensitivity"]["envoyproxy/envoy"]
    teams = saved["unlisted_teams"]
    assert (saved["main"]["n_lost"], saved["main"]["n_prs"]) == (7, 116)
    assert (teams["files_left_out"], teams["prs_with_such_a_file"]) == (199, 79)
    lost = {k: teams[k]["n_lost"] for k in ("members_guessed", "docs_team_is_every_maintainer", "docs_team_is_one_guessed_member", "all_three_are_every_maintainer")}
    assert list(lost.values()) == [43, 15, 56, 8]


def test_lenient_grading_only_forgives_what_it_says() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import export_v3_macros as ex

    grade = ex.lenient_grader()
    converted = ex._converted_answers()
    assert {q: a for q, a in converted.items() if q.endswith("T05")} == {
        "s101_T05": "-740", "s102_T05": "-260", "s103_T05": "-635", "s104_T05": "-385", "s105_T05": "-685"}
    assert {a for q, a in converted.items() if q.endswith("T06")} == {"No"} and len(converted) == 10

    def reply(text: str, gold: str, qid: str = "mh_001", right: bool = False, declined: bool = False) -> str:
        return grade({"qid": qid, "gold": gold, "pred_allowed": text, "correct_allowed": right, "abstained_allowed": declined})

    assert reply("FINAL: Alameda", "Alameda Research") == "right"
    assert reply("FINAL: True", "Yes") == "right"
    assert reply("FINAL: Alameda", "FTX") == "wrong"
    assert reply("FINAL: False", "Yes") == "wrong"
    assert reply("FINAL: -740", "27", "s101_T05") == "right"
    assert reply("FINAL: \u2212740 seconds", "27", "s101_T05") == "right"
    assert reply("FINAL: 740", "27", "s101_T05") == "wrong"
    assert reply("FINAL: -740", "27", "s101_T07") == "wrong"
    assert reply("FINAL: No", "Yes", "s101_T06") == "right"
    assert reply("FINAL: Not mentioned in the provided context.", "FTX") == "declined"
    # Replies the released grader already settled keep their grade
    assert reply("FINAL: 12", "12", right=True) == "right"
    assert reply("FINAL: Yes", "Yes", declined=True) == "declined"


def test_codeowners_patterns_follow_github() -> None:
    """The examples in GitHub's CODEOWNERS documentation, and names with a wildcard that match a directory."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from exp1_codeowners_trace import _match_codeowners_pattern as match

    cases = {
        "*": (["a.md", "src/deep/a.py"], []),
        "*.js": (["a.js", "web/a.js"], ["a.json", "web/a.jsx"]),
        "/build/logs/": (["build/logs/x", "build/logs/deep/x"], ["build/logs", "ci/build/logs/x"]),
        "docs/*": (["docs/start.md"], ["docs/build/fix.md", "app/docs/start.md"]),
        "apps/": (["apps/x", "web/apps/deep/x"], ["apps", "myapps/x"]),
        "**/logs": (["logs/x", "build/logs/x", "deep/build/logs"], ["blogs/x"]),
        "/docs": (["docs", "docs/deep/x"], ["docs.md", "web/docs/x"]),
        "a/**/z": (["a/z", "a/b/c/z", "a/b/z/x"], ["a/bz", "b/a/z"]),
        "/tests/**/*nemotron*": (["tests/x_nemotron.py", "tests/models/nemotron_small/test_a.py"], ["src/nemotron.py"]),
        "": ([], ["a.md"]),
    }
    for pattern, (yes, no) in cases.items():
        assert [p for p in yes if not match(pattern, p)] == [], pattern
        assert [p for p in no if match(pattern, p)] == [], pattern


def test_a_rule_without_an_owner_takes_its_files_away_from_earlier_rules() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    import exp1_codeowners_trace as e1
    import exp1b_fixed_k_replay as e1b

    rules = e1._parse_codeowners_rules("# who reviews\n/src/ @Ann @bob  # core\n/src/free/\n/lib/ @UNOWNED\n")
    assert rules == [{"pattern": "/src/", "owners": ["@Ann", "@bob"]}, {"pattern": "/src/free/", "owners": []}, {"pattern": "/lib/", "owners": []}]
    files = ["lib/x", "src/a", "src/free/b"]
    spec = {"repo": "x", "kind": "github_codeowners", "team_map": {"@x/all": ["cat"]}, "default_team": "@x/all", "rules": rules,
            "prs": [{"author": "dan", "files": files}]}
    assert e1b.deciding_rules(spec) == {"src/a": ["@ann", "@bob"]}
    acl, _, covered = e1.build_acl_for_repo(spec)
    assert [set(acl.audience(f, acl.users())) for f in files] == [{"cat"}, {"ann", "bob"}, {"cat"}] and covered == 33.33
