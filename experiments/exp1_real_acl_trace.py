"""Experiment 1: Real multi-file pull-request co-access and subsystem ACL trace evaluation.

Evaluates Isolated-PerUser, Monolithic-Lattice, Group-Cover (Arm B), and Lazy-Meet Factoring (LMF)
on real merged multi-file pull requests from ml-explore/mlx and nautechsystems/nautilus_trader,
plus reproduces the 10,000-principal synthetic scaling sweep for direct comparison.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

from lmf_clp.acl import InMemoryAcl, ManualClock
from lmf_clp.ledger import build_document_ledger, join_document_ledgers
from lmf_clp.store import ArtifactRegistry, ArtifactSpec, LmfStore, Refused


def _subsystem_of(repo: str, path: str) -> str:
    parts = [p for p in path.split("/") if p]
    if len(parts) == 1:
        return f"{repo}:root"
    if parts[0] in {"src", "crates", "mlx", "python", "nautilus_trader", "tests"} and len(parts) >= 2:
        return f"{repo}:{parts[0]}/{parts[1]}"
    return f"{repo}:{parts[0]}"


def _is_sensitive_path(path: str, policy: str) -> str:
    """Classify file ACL tier under three realistic enterprise repository policies."""
    low = path.lower()
    if policy == "open_core":
        # ~15% narrow (CI, internal configs, private scripts), ~45% team, ~40% org-wide headers/docs
        if any(x in low for x in (".github/", "ci", "config", "docker", "bench", "scripts/")):
            return "participants"
        if any(low.endswith(ext) for ext in (".h", ".md", ".rst", ".pxd", "mod.rs", "__init__.py")):
            return "org"
        return "team"
    if policy == "subsystem_scoped":
        # ~30% narrow (tests, configs, scripts, benchmarks), ~55% subsystem team, ~15% org-wide docs/top-API
        if any(x in low for x in ("test", "bench", ".github", "script", "config", "example")):
            return "participants"
        if any(low.endswith(ext) for ext in (".md", "__init__.py")):
            return "org"
        return "team"
    # least_privilege: ~45% narrow (tests, impl leaves with <=3 touchers), ~55% subsystem team, 0% global
    if any(x in low for x in ("test", "bench", ".github", "script", "config", "example", "detail")):
        return "participants"
    return "team"


def evaluate_policy_on_prs(prs: list[dict], policy: str) -> dict:
    acl = InMemoryAcl()
    principals: set[str] = set()
    subsys_members: dict[str, set[str]] = defaultdict(set)
    file_participants: dict[str, set[str]] = defaultdict(set)
    file_subsys: dict[str, str] = {}

    multi_prs = []
    for pr in prs:
        repo = pr["repo"]
        author = (pr.get("author") or {}).get("login") or "anon"
        reviewers = [
            (rv.get("author") or {}).get("login")
            for rv in (pr.get("reviews", {}).get("nodes") or [])
            if (rv.get("author") or {}).get("login")
        ]
        actors = {author} | set(reviewers)
        files = [f"{repo}::{fn['path']}" for fn in (pr.get("files", {}).get("nodes") or []) if fn.get("path")]
        if len(files) < 2:
            continue
        principals |= actors
        for f in files:
            raw_path = f.split("::", 1)[1]
            sub = _subsystem_of(repo, raw_path)
            file_subsys[f] = sub
            subsys_members[sub] |= actors
            file_participants[f] |= actors
        multi_prs.append({"repo": repo, "principal": author, "actors": sorted(actors), "files": sorted(set(files))})

    # Register users and groups
    for u in sorted(principals):
        u_groups = {"org_all", f"user:{u}"}
        for sub, members in subsys_members.items():
            if u in members:
                u_groups.add(f"team:{sub}")
        acl.add_user(u, u_groups)

    for f, sub in file_subsys.items():
        raw_path = f.split("::", 1)[1]
        tier = _is_sensitive_path(raw_path, policy)
        if tier == "org":
            acl.set_doc_acl(f, {"org_all"})
        elif tier == "team":
            acl.set_doc_acl(f, {f"team:{sub}"})
        else:
            acl.set_doc_acl(f, {f"user:{u}" for u in file_participants[f]})

    # Replay chronological multi-file queries (each PR replayed across its author + reviewers as concurrent agents)
    queries: list[tuple[str, tuple[str, ...]]] = []
    for item in multi_prs:
        f_tuple = tuple(item["files"][:8])  # bound working set to 2..8 files as in enterprise multi-doc synthesis
        if len(f_tuple) < 2:
            continue
        for actor in item["actors"]:
            if all(acl.can_read(actor, d) for d in f_tuple):
                queries.append((actor, f_tuple))

    # Measure audiences, narrow mass (<= 3 principals), Arm B dominance, and cache work
    all_users = acl.users()
    doc_aud_size = {d: len(acl.audience(d, all_users)) for d in file_subsys}

    mono_narrow_reads = 0
    arm_b_narrow_reads = 0
    arm_b_subset_holds = 0
    doc_narrow_units = 0
    total_doc_units = 0

    seen_per_user_docs: set[tuple[str, str]] = set()
    seen_mono_tuples: set[tuple[str, ...]] = set()
    mono_doc_work = 0
    seen_lmf_components: set[str] = set()
    seen_lmf_composites: set[tuple[str, ...]] = set()
    lmf_join_arity_work = 0

    arity_counter: Counter[int] = Counter()

    for principal, f_tuple in queries:
        k = len(f_tuple)
        arity_counter[k] += 1
        meet = acl.intersection_audience(f_tuple, all_users)
        cover = acl.group_cover_audience(f_tuple)
        if cover <= meet:
            arm_b_subset_holds += 1
        is_mono_narrow = len(meet) <= 3
        if is_mono_narrow:
            mono_narrow_reads += 1
        if len(cover) <= 3:
            arm_b_narrow_reads += 1

        for d in f_tuple:
            total_doc_units += 1
            if doc_aud_size[d] <= 3:
                doc_narrow_units += 1
            seen_per_user_docs.add((principal, d))
            seen_lmf_components.add(d)

        if f_tuple not in seen_mono_tuples:
            seen_mono_tuples.add(f_tuple)
            mono_doc_work += k

        if f_tuple not in seen_lmf_composites:
            seen_lmf_composites.add(f_tuple)
            lmf_join_arity_work += k

    n_q = len(queries)
    per_user_work = len(seen_per_user_docs)
    lmf_comp_work = len(seen_lmf_components)

    m1 = doc_narrow_units / total_doc_units if total_doc_units else 0.0
    m2_by_rho = {}
    compute_ratio_by_rho = {}
    for rho in (0.10, 0.15, 0.25, 0.50):
        # M2: narrow component work + narrow join work weighted by rho, divided by total weighted work
        narrow_join_units = sum(
            rho * len(ft)
            for _, ft in queries
            if len(acl.intersection_audience(ft, all_users)) <= 3
        )
        all_join_units = sum(rho * len(ft) for _, ft in queries)
        m2 = (doc_narrow_units + narrow_join_units) / (total_doc_units + all_join_units)
        m2_by_rho[f"{rho:.2f}"] = round(m2 * 100.0, 2)

        total_lmf_work = lmf_comp_work + rho * lmf_join_arity_work
        compute_ratio_by_rho[f"{rho:.2f}"] = {
            "vs_per_user": round(total_lmf_work / per_user_work, 3) if per_user_work else 0.0,
            "vs_mono_lattice": round(total_lmf_work / mono_doc_work, 3) if mono_doc_work else 0.0,
        }

    return {
        "policy": policy,
        "principals": len(all_users),
        "distinct_files": len(file_subsys),
        "subsystems": len(subsys_members),
        "multi_file_prs": len(multi_prs),
        "entitled_queries": n_q,
        "mean_k": round(total_doc_units / n_q, 2) if n_q else 0.0,
        "prop1_cover_subset_rate": round(arm_b_subset_holds / n_q, 4) if n_q else 1.0,
        "mono_narrow_pct": round(100.0 * mono_narrow_reads / n_q, 2) if n_q else 0.0,
        "arm_b_cover_narrow_pct": round(100.0 * arm_b_narrow_reads / n_q, 2) if n_q else 0.0,
        "lmf_m1_doc_narrow_pct": round(100.0 * m1, 2),
        "lmf_m2_narrow_pct_by_rho": m2_by_rho,
        "per_user_doc_computes": per_user_work,
        "mono_lattice_doc_computes": mono_doc_work,
        "lmf_component_computes": lmf_comp_work,
        "lmf_distinct_joins": len(seen_lmf_composites),
        "lmf_compute_ratio_by_rho": compute_ratio_by_rho,
    }


def measure_refusal_timing_and_epoch_scaling(seed: int = 20261208) -> dict:
    """Measure refusal latency across (missing, cold, hot-cached) docs and 10k-user scoped-epoch renewal."""
    rng = random.Random(seed)
    acl = InMemoryAcl()
    acl.add_user("victim", {"all_eng", "sec_restricted"})
    acl.add_user("attacker", {"all_eng"})
    acl.set_doc_acl("open_doc.py", {"all_eng"})
    acl.set_doc_acl("sec_cold_01.py", {"sec_restricted"})
    acl.set_doc_acl("sec_warm_01.py", {"sec_restricted"})

    reg = ArtifactRegistry(
        [
            ArtifactSpec(
                "clp_ledger",
                lambda _k, d, v, txt: build_document_ledger(d, v, txt).to_bytes(),
                join_document_ledgers,
                "1",
            )
        ]
    )
    store = LmfStore(acl=acl, registry=reg, lease_s=30.0)
    store.put_document("open_doc.py", "OPEN_TIMEOUT_MS = 500\n", precompute=False)
    store.put_document("sec_cold_01.py", "COLD_SECRET_KEY_LIMIT = 9000\n", precompute=False)
    store.put_document("sec_warm_01.py", "WARM_SECRET_KEY_LIMIT = 9000\n", precompute=False)

    # Victim populates open_doc.py + sec_warm_01.py into both Tier-1 and Tier-2 and holds active leases;
    # Attacker reads open_doc.py once so open_doc.py has an active attacker lease across all probes.
    store.query("victim", ["open_doc.py", "sec_warm_01.py"], kind="clp_ledger")
    store.query("attacker", ["open_doc.py"], kind="clp_ledger")

    # Warm-up loop
    for _ in range(50):
        for target in ("sec_miss_01.py", "sec_cold_01.py", "sec_warm_01.py"):
            try:
                store.query("attacker", ["open_doc.py", target], kind="clp_ledger")
            except Refused:
                pass

    samples_us: dict[str, list[float]] = {"missing": [], "cold": [], "hot": []}
    labels = ["missing", "cold", "hot"]
    for _ in range(1000):
        order = list(labels)
        rng.shuffle(order)
        for kind_lbl in order:
            target = (
                "sec_miss_01.py"
                if kind_lbl == "missing"
                else ("sec_cold_01.py" if kind_lbl == "cold" else "sec_warm_01.py")
            )
            t0 = time.perf_counter_ns()
            try:
                store.query("attacker", ["open_doc.py", target], kind="clp_ledger")
                raise AssertionError("Attacker must be refused")
            except Refused:
                dt_us = (time.perf_counter_ns() - t0) / 1000.0
            samples_us[kind_lbl].append(dt_us)

    def _stats(xs: list[float]) -> dict:
        s = sorted(xs)
        n = len(s)
        mean = sum(s) / n
        var = sum((x - mean) ** 2 for x in s) / max(n - 1, 1)
        return {
            "n": n,
            "mean_us": round(mean, 3),
            "median_us": round(s[n // 2], 3),
            "iqr_us": round(s[(3 * n) // 4] - s[n // 4], 3),
            "std_us": round(math.sqrt(var), 3),
        }

    def _welch(a: list[float], b: list[float]) -> dict:
        ma, mb = sum(a) / len(a), sum(b) / len(b)
        va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
        vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
        se = math.sqrt(va / len(a) + vb / len(b))
        t_val = (ma - mb) / se if se > 1e-12 else 0.0
        p_val = math.erfc(abs(t_val) / math.sqrt(2.0))
        return {"diff_mean_us": round(ma - mb, 3), "welch_t": round(t_val, 3), "p_value": round(p_val, 4)}

    # Empirical value-threshold 10-bin mutual information I(Latency; Hot vs Cold)
    # Use value cutoffs (so identical 24 MHz timer ticks land in the SAME bin rather than splitting by list order!)
    hc_lat = samples_us["hot"] + samples_us["cold"]
    hc_lbl = [1] * 1000 + [0] * 1000
    n_hc = len(hc_lat)
    sorted_vals = sorted(hc_lat)
    cutoffs = sorted(set(sorted_vals[min(n_hc - 1, (k * n_hc) // 10)] for k in range(1, 10)))

    def _val_bin(v: float) -> int:
        b = 0
        for c_val in cutoffs:
            if v > c_val:
                b += 1
            else:
                break
        return b

    n_bins = len(cutoffs) + 1
    joint = [[0, 0] for _ in range(n_bins)]
    cb = [0] * n_bins
    for val, y_i in zip(hc_lat, hc_lbl):
        b_i = _val_bin(val)
        joint[b_i][y_i] += 1
        cb[b_i] += 1
    mi_bits = 0.0
    for b_i in range(n_bins):
        for y_i in (0, 1):
            c = joint[b_i][y_i]
            if c > 0:
                mi_bits += (c / n_hc) * math.log2((c / n_hc) / ((cb[b_i] / n_hc) * 0.5))

    # 10,000-principal org churn: compare global epoch vs scoped pair_epoch lease renewals
    class _GlobalOnlyAcl(InMemoryAcl):
        def pair_epoch(self, principal: str, doc_id: str) -> tuple[int, int]:
            _ = (principal, doc_id)
            return (self.epoch(), 0)

    def _run_churn(use_scoped: bool) -> dict:
        c_rng = random.Random(seed)
        clk = ManualClock(1000.0)
        org_acl = InMemoryAcl() if use_scoped else _GlobalOnlyAcl()
        for uid in range(10_000):
            org_acl.add_user(f"u{uid:04d}", {f"team_{uid % 100}"})
        for did in range(500):
            org_acl.set_doc_acl(f"doc_{did:03d}.py", {f"team_{did % 100}"})
        st = LmfStore(acl=org_acl, registry=reg, clock=clk, lease_s=30.0, push=False)
        for did in range(100):
            st.put_document(f"doc_{did:03d}.py", f"VAL = {did}\n", precompute=False)
        active_pairs = [(f"u{i:04d}", f"doc_{i % 100:03d}.py") for i in range(1000)]
        for u_id, d_id in active_pairs:
            st.query(u_id, [d_id], kind="clp_ledger")

        # 200 random user revocations + 50 document ACL expansions across the 10,000-user org during 30s window
        revoked_users: set[str] = set()
        for _ in range(200):
            uid = c_rng.randrange(10_000)
            u_str = f"u{uid:04d}"
            org_acl.revoke_membership(u_str, f"team_{uid % 100}")
            revoked_users.add(u_str)
        for _ in range(50):
            did = c_rng.randrange(500)
            org_acl.set_doc_acl(f"doc_{did:03d}.py", {f"team_{did % 100}", "audit_ro"})

        clk.advance(31.0)
        before_ren = int(st.stats()["lease_renewals"] or 0)
        before_chk = int(st.stats()["provider_checks"] or 0)
        false_grants = 0
        still_entitled = 0
        for u_id, d_id in active_pairs:
            if u_id in revoked_users:
                try:
                    st.query(u_id, [d_id], kind="clp_ledger")
                    false_grants += 1
                except Refused:
                    pass
            else:
                still_entitled += 1
                st.query(u_id, [d_id], kind="clp_ledger")
        renewals = int(st.stats()["lease_renewals"] or 0) - before_ren
        full_checks = int(st.stats()["provider_checks"] or 0) - before_chk
        return {
            "active_leases_tested": len(active_pairs),
            "still_entitled_readers": still_entitled,
            "o1_epoch_renewals": renewals,
            "full_provider_rechecks": full_checks,
            "o1_renewal_rate_pct": round(100.0 * renewals / max(still_entitled, 1), 2),
            "revoked_false_grants": false_grants,
        }

    return {
        "refusal_timing_3000_probes": {
            "missing_doc": _stats(samples_us["missing"]),
            "existing_cold_doc": _stats(samples_us["cold"]),
            "existing_hot_cached_doc": _stats(samples_us["hot"]),
            "hot_vs_cold": _welch(samples_us["hot"], samples_us["cold"]),
            "missing_vs_cold": _welch(samples_us["missing"], samples_us["cold"]),
            "hot_vs_cold_mi_plugin_bits": round(mi_bits, 5),
        },
        "org_10k_churn_250_mutations": {
            "global_epoch_baseline": _run_churn(use_scoped=False),
            "scoped_pair_epoch": _run_churn(use_scoped=True),
        },
    }


def main() -> None:
    import sys

    root = Path(__file__).resolve().parent
    data_file = Path(sys.argv[1]) if len(sys.argv) > 1 else (root / "data" / "real_github_prs.json")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else (root / "results" / "exp1_real_trace.json")
    raw_txt = data_file.read_text(encoding="utf-8")
    raw = json.loads(raw_txt[raw_txt.find('{"data":'):])
    prs: list[dict] = []
    for repo_key, repo_name in (("mlx", "ml-explore/mlx"), ("nautilus", "nautechsystems/nautilus_trader")):
        for node in raw["data"][repo_key]["pullRequests"]["nodes"]:
            row = dict(node)
            row["repo"] = repo_name
            prs.append(row)

    results = {
        "trace_sha256": hashlib.sha256(data_file.read_bytes()).hexdigest(),
        "source_repos": ["ml-explore/mlx", "nautechsystems/nautilus_trader"],
        "fetched_merged_prs": len(prs),
        "policies": [
            evaluate_policy_on_prs(prs, "open_core"),
            evaluate_policy_on_prs(prs, "subsystem_scoped"),
            evaluate_policy_on_prs(prs, "least_privilege"),
        ],
        "security_and_scaling_microbenchmarks": measure_refusal_timing_and_epoch_scaling(),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
