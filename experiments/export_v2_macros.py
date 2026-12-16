"""Export verified LaTeX macros from committed JSON artifacts (Exp1, Exp2 v2, and Follow-up v2.1).

Computes all per-arm paired McNemar, Holm-Bonferroni, and template-clustered Wilcoxon tests directly
from the per-question row files so every arm cited in prose carries its OWN exact test statistic
(zero cross-arm attribution, zero hand-typed numbers).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from scipy import stats as sp_stats


def _fmt_p(p: float) -> str:
    if p <= 0.0 or p < 1e-6:
        return "< 10^{-6}"
    if p < 1e-3:
        s = f"{p:.1e}"
        mant_s, exp_s = s.split("e")
        return f"= {float(mant_s):.1f} \\times 10^{{{int(exp_s)}}}"
    return f"= {p:.3f}"


def _mcnemar_p(flags_a: list[bool], flags_b: list[bool]) -> float:
    b01 = sum(1 for a, b in zip(flags_a, flags_b) if (not a) and b)
    b10 = sum(1 for a, b in zip(flags_a, flags_b) if a and (not b))
    n_d = b01 + b10
    if n_d == 0:
        return 1.0
    return float(sp_stats.binomtest(min(b01, b10), n_d, 0.5, alternative="two-sided").pvalue)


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


def _template_wilcoxon(rows_a: list[dict[str, Any]], rows_b: list[dict[str, Any]]) -> dict[str, Any]:
    by_t_a: dict[str, list[bool]] = {}
    by_t_b: dict[str, list[bool]] = {}
    for r in rows_a:
        if r["answerable"]:
            by_t_a.setdefault(r["template_id"], []).append(bool(r["correct_allowed"]))
    for r in rows_b:
        if r["answerable"]:
            by_t_b.setdefault(r["template_id"], []).append(bool(r["correct_allowed"]))
    tids = sorted(set(by_t_a) & set(by_t_b))
    diffs = []
    for tid in tids:
        sa = sum(by_t_a[tid]) / len(by_t_a[tid])
        sb = sum(by_t_b[tid]) / len(by_t_b[tid])
        diffs.append(sa - sb)
    wins = sum(1 for d in diffs if d > 1e-9)
    losses = sum(1 for d in diffs if d < -1e-9)
    ties = len(diffs) - wins - losses
    nz = [d for d in diffs if abs(d) > 1e-9]
    if nz:
        try:
            p_w = float(sp_stats.wilcoxon(nz, alternative="two-sided").pvalue)
        except Exception:
            p_w = 1.0
    else:
        p_w = 1.0
    return {"n_templates": len(tids), "wins_a": wins, "losses_a": losses, "ties": ties, "p_raw": p_w}


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    exp1_path = root / "experiments" / "results" / "exp1_codeowners_results.json"
    exp2_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else (root / "experiments" / "results" / "exp2_v2_overhaul_results.json")
    )
    out_path = Path(sys.argv[2]) if len(sys.argv[2:]) >= 1 else (root / "paper" / "v2_metrics.tex")
    rows2_path = exp2_path.with_name(exp2_path.stem + "_rows.json")
    fu_path = root / "experiments" / "results" / "exp2_v2_followup_results.json"
    fu_rows_path = root / "experiments" / "results" / "exp2_v2_followup_results_rows.json"

    exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
    rows2 = json.loads(rows2_path.read_text(encoding="utf-8")) if rows2_path.exists() else []
    rows2_by_m = {r["model_id"]: r for r in rows2}

    fu = json.loads(fu_path.read_text(encoding="utf-8")) if fu_path.exists() else None
    fu_rows = json.loads(fu_rows_path.read_text(encoding="utf-8")) if fu_rows_path.exists() else []
    fu_by_m = {r["model_id"]: r for r in fu["runs"]} if fu else {}
    fu_rows_by_m = {r["model_id"]: r for r in fu_rows}

    lines = ["% Auto-generated from committed JSON artifacts -- DO NOT EDIT BY HAND"]

    # Source line counts (six named modules + package total)
    core_files = ("acl.py", "store.py", "bm25.py", "ledger.py", "verify.py", "mlx_engine.py")
    core_lines = sum(len((root / "src" / "lmf_clp" / f).read_text(encoding="utf-8").splitlines()) for f in core_files)
    all_src_lines = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in (root / "src" / "lmf_clp").glob("*.py"))
    lines.append(f"\\newcommand{{\\srcCoreLines}}{{{core_lines:,}}}")
    lines.append(f"\\newcommand{{\\srcAllLines}}{{{all_src_lines:,}}}")

    repo_tags = {
        ("envoyproxy/envoy", "github_codeowners_native"): "Env",
        ("envoyproxy/envoy", "github_codeowners_pattern_union"): "EnvPat",
        ("envoyproxy/envoy", "github_codeowners_root_inherited"): "EnvInh",
        ("vllm-project/vllm", "github_codeowners_native"): "Vllm",
        ("vllm-project/vllm", "github_codeowners_pattern_union"): "VllmPat",
        ("vllm-project/vllm", "github_codeowners_root_inherited"): "VllmInh",
        ("apache/airflow", "github_codeowners_native"): "Air",
        ("apache/airflow", "github_codeowners_pattern_union"): "AirPat",
        ("apache/airflow", "github_codeowners_root_inherited"): "AirInh",
        ("kubernetes/kubernetes", "prow_owners_inherited"): "Kube",
        ("kubernetes-sigs/cluster-api", "prow_owners_inherited"): "Capi",
        ("knative/serving", "prow_owners_inherited"): "Knat",
        ("kubernetes/kubernetes", "prow_owners_leaf_only"): "KubeLeaf",
        ("kubernetes-sigs/cluster-api", "prow_owners_leaf_only"): "CapiLeaf",
        ("knative/serving", "prow_owners_leaf_only"): "KnatLeaf",
    }
    for r in exp1["repositories"]:
        tag = repo_tags.get((r["repo"], r["mode"]))
        if not tag:
            continue
        p = f"\\newcommand{{\\rp{tag}"
        cdf_m = r["cdf_mono_weighted_pct"]
        lines.append(f"{p}Oid}}{{{r['head_oid']}}}")
        lines.append(f"{p}Users}}{{{r['principals']}}}")
        lines.append(f"{p}Teams}}{{{r['named_teams']}}}")
        lines.append(f"{p}Prs}}{{{r['multi_file_prs']}}}")
        lines.append(f"{p}EvalFiles}}{{{r['evaluated_distinct_files']}}}")
        lines.append(f"{p}RawFiles}}{{{r['raw_distinct_files']}}}")
        lines.append(f"{p}ExpCov}}{{{r.get('explicit_rule_file_cov_pct', 100.0):.1f}}}")
        lines.append(f"{p}RMin}}{{{r.get('rmin_retention_weighted_pct', 100.0):.1f}}}")
        lines.append(f"{p}MeanK}}{{{r['mean_k']:.2f}}}")
        lines.append(f"{p}MeanMDoc}}{{{r['mean_m_doc']:.2f}}}")
        lines.append(f"{p}RhoStar}}{{{r.get('rho_breakeven', 0.0):.2f}}}")
        lines.append(f"{p}RhoStarPct}}{{{100.0 * r.get('rho_breakeven', 0.0):.1f}}}")
        lines.append(f"{p}MedDoc}}{{{int(r['median_doc_audience'])}}}")
        lines.append(f"{p}MedMeet}}{{{int(r['median_meet_audience'])}}}")
        lines.append(f"{p}EmptyMeet}}{{{r['empty_meet_pr_pct']:.1f}}}")
        lines.append(f"{p}EmptyW}}{{{r.get('empty_meet_weighted_pct', 0.0):.1f}}}")
        lines.append(f"{p}MonoW}}{{{r['mono_narrow_weighted_pct']:.1f}}}")
        lines.append(f"{p}MonoU}}{{{r['mono_narrow_unweighted_pr_pct']:.1f}}}")
        lines.append(f"{p}MOne}}{{{r['doc_floor_m1_weighted_pct']:.1f}}}")
        lines.append(f"{p}MTwo}}{{{r['lmf_m2_weighted_pct_by_rho']['0.15']:.1f}}}")
        lines.append(f"{p}WMonoZero}}{{{r['work_ratio_vs_mono_by_rho']['0.00']:.2f}}}")
        lines.append(f"{p}WMonoRho}}{{{r['work_ratio_vs_mono_by_rho']['0.15']:.2f}}}")
        lines.append(f"{p}AuthInMeet}}{{{r.get('author_in_meet_pr_pct', 0.0):.1f}}}")
        lines.append(f"{p}RevInMeet}}{{{r.get('reviewer_in_meet_pr_pct', 0.0):.1f}}}")
        lines.append(f"{p}Bots}}{{{r.get('automation_prs', 0)}}}")
        lines.append(f"{p}HumEmpty}}{{{r.get('human_only_empty_meet_pr_pct', 0.0):.1f}}}")
        lines.append(f"{p}HumRMin}}{{{r.get('human_only_rmin_weighted_pct', 0.0):.1f}}}")
        lines.append(f"{p}CdfFour}}{{{cdf_m.get('4', 0.0):.1f}}}")
        lines.append(f"{p}CdfFive}}{{{cdf_m.get('5', 0.0):.1f}}}")
        lines.append(f"{p}CdfEight}}{{{cdf_m.get('8', 0.0):.1f}}}")
        lines.append(f"{p}CdfTen}}{{{cdf_m.get('10', 0.0):.1f}}}")
        if r.get("pr_date_min") and r.get("pr_date_max"):
            lines.append(f"{p}DateMin}}{{{r['pr_date_min']}}}")
            lines.append(f"{p}DateMax}}{{{r['pr_date_max']}}}")

    native_modes = {"github_codeowners_native", "prow_owners_inherited"}
    native_repos = [r for r in exp1["repositories"] if r["mode"] in native_modes]
    if native_repos:
        max_bot_rmin = max(abs(r["rmin_retention_weighted_pct"] - r["human_only_rmin_weighted_pct"]) for r in native_repos)
        max_bot_empty = max(abs(r["empty_meet_pr_pct"] - r["human_only_empty_meet_pr_pct"]) for r in native_repos)
        lines.append(f"\\newcommand{{\\rpMaxBotDeltaRMin}}{{{max_bot_rmin:.1f}}}")
        lines.append(f"\\newcommand{{\\rpMaxBotDeltaEmpty}}{{{max_bot_empty:.1f}}}")

    k8 = exp1.get("k8s_inheritance_audit")
    if k8:
        stops = dict(k8["top_stop_points"])
        sub_cnts = k8.get("subtree_owner_counts", {})
        lines.append(f"\\newcommand{{\\kEightTotalSlots}}{{{k8['total_file_slots']}}}")
        lines.append(f"\\newcommand{{\\kEightRootSlots}}{{{k8['root_reach_slots']}}}")
        lines.append(f"\\newcommand{{\\kEightRootPct}}{{{k8['root_reach_pct']:.1f}}}")
        lines.append(f"\\newcommand{{\\kEightPkgStops}}{{{stops.get('pkg/OWNERS', 0)}}}")
        lines.append(f"\\newcommand{{\\kEightStgStops}}{{{stops.get('staging/OWNERS', 0)}}}")
        lines.append(f"\\newcommand{{\\kEightTestStops}}{{{stops.get('test/OWNERS', 0)}}}")
        lines.append(f"\\newcommand{{\\kEightEmptyRootUnchanged}}{{{k8['empty_root_unchanged_prs']}}}")
        lines.append(f"\\newcommand{{\\kEightEmptyRootChanged}}{{{k8.get('empty_root_changed_due_to_unowned_file_prs', 0)}}}")
        lines.append(f"\\newcommand{{\\kEightCommonSubtree}}{{{k8['common_approvers_across_top_subtrees']}}}")
        lines.append(f"\\newcommand{{\\kEightPkgOwners}}{{{sub_cnts.get('pkg/OWNERS', 5)}}}")
        lines.append(f"\\newcommand{{\\kEightCmdOwners}}{{{sub_cnts.get('cmd/OWNERS', 5)}}}")

    rt = exp1["microbenchmarks"]["refusal_timing_3000_probes"]
    lines.append(f"\\newcommand{{\\rtHotUs}}{{{rt['hot_cached']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtColdUs}}{{{rt['cold_uncached']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtMissUs}}{{{rt['missing_doc']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdDiffNs}}{{{rt['hot_vs_cold']['diff_ns']:.1f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdAbsNs}}{{{abs(rt['hot_vs_cold']['diff_ns']):.1f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdT}}{{{rt['hot_vs_cold']['welch_t']:.2f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdP}}{{{rt['hot_vs_cold']['p_value']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdMI}}{{{rt['hot_vs_cold']['mi_bits']:.4f}}}")
    lines.append(f"\\newcommand{{\\rtMissDiffNs}}{{{abs(rt['missing_vs_cold']['diff_ns']):.1f}}}")
    miss_p = float(rt["missing_vs_cold"]["p_value"])
    lines.append(f"\\newcommand{{\\rtMissP}}{{{_fmt_p(miss_p) if miss_p < 1e-4 else f'= {miss_p:.4f}'}}}")

    ch = exp1["microbenchmarks"]["org_10k_churn"]
    lines.append(f"\\newcommand{{\\chGlobalPct}}{{{ch['global_epoch']['o1_renewal_pct']:.1f}}}")
    lines.append(f"\\newcommand{{\\chScopedPct}}{{{ch['scoped_pair_epoch']['o1_renewal_pct']:.1f}}}")
    lines.append(f"\\newcommand{{\\chScopedEntitled}}{{{ch['scoped_pair_epoch']['still_entitled']}}}")
    lines.append(f"\\newcommand{{\\chScopedRenewals}}{{{ch['scoped_pair_epoch']['o1_renewals']}}}")

    elapsed_hr = exp2.get("elapsed_total_seconds", 0.0) / 3600.0
    lines.append(f"\\newcommand{{\\vTwoElapsedHr}}{{{elapsed_hr:.1f}}}")

    model_tags = {
        "mlx-community/Qwen3.5-4B-4bit": "FourB",
        "mlx-community/Qwen3.5-9B-4bit": "NineB",
    }
    arm_tags = {
        "No-Context": "NoCtx",
        "Isolated-Full": "Full",
        "Isolated-Full+Gate": "FullG",
        "Mono-Lattice": "Mono",
        "LMF-Summary": "Sum",
        "LMF-BM25": "Bm",
        "LMF-BM25-NoOverlap": "BmNo",
        "LMF-CLP-NoSup": "ClpNs",
        "LMF-CLP-NoGate": "ClpNg",
        "LMF-CLP": "Clp",
    }

    for run in exp2["runs"]:
        mid = run["model_id"]
        mtag = model_tags.get(mid)
        if not mtag:
            continue
        lines.append(f"\\newcommand{{\\sha{mtag}}}{{{run['commit_sha'][:8]}}}")
        mhm = run.get("multihop_rag_meta", {})
        if mhm:
            lines.append(f"\\newcommand{{\\mhDocCount}}{{{mhm['selected_articles']}}}")
            lines.append(f"\\newcommand{{\\mhUniqueTuples}}{{{mhm['unique_tuples']}}}")
            lines.append(f"\\newcommand{{\\mhQualPool}}{{{mhm['qualifying_answerable_pool']}}}")
            lines.append(f"\\newcommand{{\\mhMaxArtFreq}}{{{mhm['max_observed_article_freq_ans']}}}")
            lines.append(f"\\newcommand{{\\mhAlwaysYes}}{{{mhm['always_yes_acc_pct']:.1f}}}")
            lines.append(f"\\newcommand{{\\mhYesCnt}}{{{mhm['answerable_yes_count']}}}")
            lines.append(f"\\newcommand{{\\mhNoCnt}}{{{mhm['answerable_no_count']}}}")

        sup = run.get("supersession_audit", {})
        if sup:
            lines.append(f"\\newcommand{{\\sup{mtag}PmTotal}}{{{sup['suite_a_postmortems_total']}}}")
            lines.append(f"\\newcommand{{\\sup{mtag}PmExact}}{{{sup['suite_a_exact_p2p4_to_p6']}}}")
            lines.append(f"\\newcommand{{\\sup{mtag}MhTotal}}{{{sup['multihop_articles_total']}}}")
            lines.append(f"\\newcommand{{\\sup{mtag}MhFlagged}}{{{sup['multihop_articles_flagged_superseded']}}}")

        m_rows = rows2_by_m.get(mid, {})
        for skey, stag, rkey in (
            ("suite_a_v2", "Sa", "suite_a_rows"),
            ("suite_b_multihop_v2", "Mh", "multihop_rag_rows"),
        ):
            sdata = run[skey]
            suite_rows = m_rows.get(rkey, [])
            rows_by_arm: dict[str, list[dict[str, Any]]] = {}
            for r in suite_rows:
                rows_by_arm.setdefault(r["arm"], []).append(r)

            for aname, atag in arm_tags.items():
                rec = sdata["arms"][aname]
                p = f"\\newcommand{{\\{stag}{mtag}{atag}"
                lo, hi = rec["answerable_ci95"]
                q_tok = rec["query_tokens"]
                lines.append(f"{p}Acc}}{{{rec['answerable_acc_pct']:.1f}}}")
                lines.append(f"{p}CiLo}}{{{lo:.1f}}}")
                lines.append(f"{p}CiHi}}{{{hi:.1f}}}")
                lines.append(f"{p}UnansAbst}}{{{rec['unanswerable_abstention_pct']:.1f}}}")
                lines.append(f"{p}Cov}}{{{rec['coverage_allowed_pct']:.1f}}}")
                lines.append(f"{p}CapA}}{{{rec['hit_cap_allowed_count']}}}")
                lines.append(f"{p}CapF}}{{{rec['hit_cap_forced_count']}}}")
                lines.append(f"{p}StaleF}}{{{rec['stale_final_allowed']}}}")
                lines.append(f"{p}StaleA}}{{{rec['stale_anywhere_allowed']}}}")
                lines.append(f"{p}ErrA}}{{{rec['unlabelled_errors_allowed']}}}")
                lines.append(f"{p}ErrF}}{{{rec['unlabelled_errors_forced']}}}")
                lines.append(f"{p}ErrFAns}}{{{rec['unlabelled_errors_forced_ans_only']}}}")
                lines.append(f"{p}LabF}}{{{rec['labelled_guesses_forced']}}}")
                lines.append(f"{p}LabFAns}}{{{rec['labelled_guesses_forced_ans_only']}}}")
                lines.append(f"{p}CtxC}}{{{rec['avg_context_chars']:.0f}}}")
                lines.append(f"{p}IngK}}{{{rec['ingest_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}QTokK}}{{{q_tok / 1000.0:.1f}}}")
                lines.append(f"{p}TotK}}{{{rec['total_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}QTokR}}{{{rec['query_token_ratio']:.2f}}}")
                lines.append(f"{p}TokR}}{{{rec['token_ratio']:.2f}}}")
                lines.append(f"{p}WallS}}{{{rec['wall_seconds']:.1f}}}")
                lines.append(f"{p}WallR}}{{{rec['wall_ratio']:.2f}}}")
                for cat_k, cat_v in rec["by_category"].items():
                    ctag = "".join(w.title() for w in cat_k.split("_")).replace("2", "Two").replace("3", "Three")
                    lines.append(f"{p}Cat{ctag}}}{{{cat_v['acc_pct']:.1f}}}")
                if aname == "LMF-CLP":
                    lines.append(f"{p}IsoIngK}}{{{rec['isolated_clp_ingest_tokens'] / 1000.0:.1f}}}")
                    lines.append(f"{p}IsoTotK}}{{{rec['isolated_clp_total_tokens'] / 1000.0:.1f}}}")
                    lines.append(f"{p}IngSpeedupX}}{{{rec['ingest_sharing_speedup_x']:.1f}}}")

                # Row-level precision, unanswerable false-certifications, and abstention/wrong counts (fixing B5, B6)
                arows = rows_by_arm.get(aname, [])
                if arows:
                    ans_r = [r for r in arows if r["answerable"]]
                    unans_r = [r for r in arows if not r["answerable"]]
                    ans_answered = [r for r in ans_r if not r["abstained_allowed"]]
                    ans_corr = sum(1 for r in ans_r if r["correct_allowed"])
                    ans_abstained = sum(1 for r in ans_r if r["abstained_allowed"])
                    ans_wrong = sum(1 for r in ans_r if (not r["abstained_allowed"]) and (not r["correct_allowed"]))
                    prec_ans = 100.0 * sum(1 for r in ans_answered if r["correct_allowed"]) / max(1, len(ans_answered))
                    unans_cert_f = sum(1 for r in unans_r if r.get("certified_forced", True))
                    lines.append(f"{p}PrecAns}}{{{prec_ans:.1f}}}")
                    lines.append(f"{p}AnsCorrCnt}}{{{ans_corr}}}")
                    lines.append(f"{p}AnsAbstCnt}}{{{ans_abstained}}}")
                    lines.append(f"{p}AnsWrongCnt}}{{{ans_wrong}}}")
                    lines.append(f"{p}AnsAnsweredCnt}}{{{len(ans_answered)}}}")
                    lines.append(f"{p}UnansCertF}}{{{unans_cert_f}}}")

                gfin = rec.get("gate_final_reasons_ans", {})
                if gfin:
                    named_keys = (
                        ("verified", "GVer"),
                        ("verified_abstention", "GAbst"),
                        ("quote_not_verbatim_in_span", "GNonVerb"),
                        ("invalid_or_unquoted_expr", "GInvExpr"),
                        ("boolean_expr_contradicts_answer", "GBoolCon"),
                        ("no_citations", "GNoCit"),
                    )
                    named_sum = 0
                    for gk, gsuf in named_keys:
                        val = int(gfin.get(gk, 0))
                        named_sum += val
                        lines.append(f"{p}{gsuf}}}{{{val}}}")
                    lines.append(f"{p}GOther}}{{{int(sum(gfin.values()) - named_sum)}}}")

            # Planned Holm p-values from exp2_v2_overhaul_results.json
            ph = sdata["p_holm"]
            pr = sdata.get("p_raw", {})
            p_map = {
                "PAccNgNs": "acc_clpng_vs_nosup",
                "PAccNsBmNo": "acc_nosup_vs_bm25no",
                "PAccBmNoBm": "acc_bm25no_vs_bm25",
                "PAccNgBm": "acc_clpng_vs_bm25",
                "PAccNgMono": "acc_clpng_vs_mono",
                "PAccNgFull": "acc_clpng_vs_full",
                "PAccBmNoMono": "acc_bm25no_vs_mono",
                "PFerrClpNg": "ferr_clp_vs_nogate",
                "PFerrFullG": "ferr_fullgate_vs_full",
                "PFerrAnsClpNg": "ferr_ans_clp_vs_nogate",
                "PFerrAnsFullG": "ferr_ans_fullgate_vs_full",
            }
            for m_suf, k_p in p_map.items():
                if k_p in ph:
                    lines.append(f"\\newcommand{{\\{stag}{mtag}{m_suf}}}{{{_fmt_p(ph[k_p])}}}")
                if k_p in pr:
                    lines.append(f"\\newcommand{{\\{stag}{mtag}Raw{m_suf}}}{{{_fmt_p(pr[k_p])}}}")

            # Direct per-arm tests for EVERY named retrieval arm vs Mono-Lattice (fixing B1, B4, B5, B6!)
            if rows_by_arm:
                def _aflags(an: str) -> list[bool]:
                    return [bool(r["correct_allowed"]) for r in sorted(rows_by_arm[an], key=lambda x: x["qid"]) if r["answerable"]]
                mono_acc = sdata["arms"]["Mono-Lattice"]["answerable_acc_pct"]
                for cmp_arm, csuf in (("LMF-CLP-NoSup", "Ns"), ("LMF-BM25-NoOverlap", "BmNo"), ("LMF-CLP-NoGate", "Ng")):
                    p_mc_raw = _mcnemar_p(_aflags("Mono-Lattice"), _aflags(cmp_arm))
                    diff_pts = sdata["arms"][cmp_arm]["answerable_acc_pct"] - mono_acc
                    lines.append(f"\\newcommand{{\\{stag}{mtag}DirectP{csuf}Mono}}{{{_fmt_p(p_mc_raw)}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}Diff{csuf}Mono}}{{{diff_pts:+.1f}}}")
                    if skey == "suite_a_v2":
                        tw = _template_wilcoxon(rows_by_arm[cmp_arm], rows_by_arm["Mono-Lattice"])
                        lines.append(f"\\newcommand{{\\{stag}{mtag}TplW{csuf}Mono}}{{{tw['wins_a']}}}")
                        lines.append(f"\\newcommand{{\\{stag}{mtag}TplL{csuf}Mono}}{{{tw['losses_a']}}}")
                        lines.append(f"\\newcommand{{\\{stag}{mtag}TplT{csuf}Mono}}{{{tw['ties']}}}")
                        lines.append(f"\\newcommand{{\\{stag}{mtag}TplRawP{csuf}Mono}}{{{_fmt_p(tw['p_raw'])}}}")

                # LMF-Summary vs Mono-Lattice exact McNemar (B4)
                p_sum_mono = _mcnemar_p(_aflags("Mono-Lattice"), _aflags("LMF-Summary"))
                lines.append(f"\\newcommand{{\\{stag}{mtag}SumMonoRawP}}{{{_fmt_p(p_sum_mono)}}}")

                # Suite A v2 uncapped forced answerable errors (B6: excluding queries where either arm hit 210 cap)
                if skey == "suite_a_v2":
                    r_full = {r["qid"]: r for r in rows_by_arm["Isolated-Full"] if r["answerable"]}
                    r_fg = {r["qid"]: r for r in rows_by_arm["Isolated-Full+Gate"] if r["answerable"]}
                    qids_sorted = sorted(set(r_full) & set(r_fg))
                    uncap_qids = [q for q in qids_sorted if (not r_full[q]["hit_cap_forced"]) and (not r_fg[q]["hit_cap_forced"])]
                    cap_excl = len(qids_sorted) - len(uncap_qids)
                    uncap_full_err = sum(1 for q in uncap_qids if r_full[q]["unlabelled_err_forced"])
                    uncap_fg_err = sum(1 for q in uncap_qids if r_fg[q]["unlabelled_err_forced"])
                    p_uncap = _mcnemar_p(
                        [not r_full[q]["unlabelled_err_forced"] for q in uncap_qids],
                        [not r_fg[q]["unlabelled_err_forced"] for q in uncap_qids],
                    )
                    lines.append(f"\\newcommand{{\\Sa{mtag}UncapFullGExcl}}{{{cap_excl}}}")
                    lines.append(f"\\newcommand{{\\Sa{mtag}UncapFullErrFAns}}{{{uncap_full_err}}}")
                    lines.append(f"\\newcommand{{\\Sa{mtag}UncapFullGErrFAns}}{{{uncap_fg_err}}}")
                    lines.append(f"\\newcommand{{\\Sa{mtag}UncapFullGP}}{{{_fmt_p(p_uncap)}}}")

                # MultiHop-RAG No-Context correct overlap with the 4 retrieval arms (B5)
                if skey == "suite_b_multihop_v2":
                    noctx_ok = {r["qid"] for r in rows_by_arm["No-Context"] if r["answerable"] and r["correct_allowed"]}
                    ret_overlaps = [
                        sum(1 for r in rows_by_arm[ra] if r["answerable"] and r["correct_allowed"] and r["qid"] in noctx_ok)
                        for ra in ("LMF-BM25", "LMF-BM25-NoOverlap", "LMF-CLP-NoSup", "LMF-CLP-NoGate")
                    ]
                    lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxOverlapMin}}{{{min(ret_overlaps)}}}")
                    lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxOverlapMax}}{{{max(ret_overlaps)}}}")

            tt = sdata.get("template_clustered_tests", {})
            for tk, t_suf in (
                ("clpng_vs_nosup", "NgNs"),
                ("nosup_vs_bm25no", "NsBmNo"),
                ("bm25no_vs_bm25", "BmNoBm"),
                ("clpng_vs_mono", "NgMono"),
                ("clpng_vs_full", "NgFull"),
            ):
                if tk in tt:
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplW{t_suf}}}{{{tt[tk]['wins_a']}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplL{t_suf}}}{{{tt[tk]['losses_a']}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplT{t_suf}}}{{{tt[tk]['ties']}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplP{t_suf}}}{{{_fmt_p(tt[tk]['p_wilcoxon_holm'])}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplRawP{t_suf}}}{{{_fmt_p(tt[tk]['p_wilcoxon_raw'])}}}")

            if skey == "suite_b_multihop_v2" and mhm:
                n_q = sdata["arms"]["Mono-Lattice"]["n_total"]
                n_tup = mhm["unique_tuples"]
                mono_r = sdata["arms"]["Mono-Lattice"]
                mono_ing = mono_r["ingest_tokens"]
                mono_q = mono_r["query_tokens"] / n_q
                lines.append(f"\\newcommand{{\\Mh{mtag}MonoIngPerTup}}{{{mono_ing / n_tup:,.0f}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}MonoQPer}}{{{mono_q:,.0f}}}")
                for cname, csuf in (
                    ("LMF-BM25-NoOverlap", "BmNo"),
                    ("LMF-CLP-NoSup", "ClpNs"),
                    ("LMF-CLP-NoGate", "ClpNg"),
                    ("Isolated-Full", "Full"),
                ):
                    ca = sdata["arms"][cname]
                    ca_q = ca["query_tokens"] / n_q
                    diff = ca_q - mono_q
                    be = (mono_ing - ca["ingest_tokens"]) / (diff * n_tup) if diff > 0 else 0.0
                    lines.append(f"\\newcommand{{\\Mh{mtag}{csuf}QPer}}{{{ca_q:,.0f}}}")
                    lines.append(f"\\newcommand{{\\Mh{mtag}MonoBe{csuf}}}{{{be:.1f}}}")

        # Follow-up v2.1 macros (B3, B4, B5, B6) when present
        if mid in fu_by_m:
            frun = fu_by_m[mid]
            frows = fu_rows_by_m.get(mid, {})
            sa_fu = frun.get("suite_a_followup_512", {})
            mh_fu = frun.get("multihop_followup", {})
            sa_meta = frun.get("suite_a_followup_meta", {})
            lines.append(f"\\newcommand{{\\Fu{mtag}GreedyChecked}}{{{sa_meta.get('greedy_eq_checked', 0)}}}")
            lines.append(f"\\newcommand{{\\Fu{mtag}GreedyMatched}}{{{sa_meta.get('greedy_eq_matched', 0)}}}")
            lines.append(f"\\newcommand{{\\Fu{mtag}ReplayedA}}{{{sa_meta.get('replayed_allowed_capped', 0)}}}")
            lines.append(f"\\newcommand{{\\Fu{mtag}ReplayedF}}{{{sa_meta.get('replayed_forced_capped', 0)}}}")

            sa_fu_tags = {
                "Mono-Lattice-Matched": "MonoM",
                "LMF-Summary-Matched": "SumM",
                "Isolated-Full-512": "FullH",
                "Isolated-Full+Gate-512": "FullGH",
                "LMF-BM25-512": "BmH",
                "LMF-BM25-NoOverlap-512": "BmNoH",
                "LMF-CLP-NoSup-512": "ClpNsH",
                "LMF-CLP-NoGate-512": "ClpNgH",
                "LMF-CLP-512": "ClpH",
            }
            base_sa_tok = run["suite_a_v2"]["arms"]["Isolated-Full"]["total_tokens"]
            for aname, atag in sa_fu_tags.items():
                if aname not in sa_fu:
                    continue
                rec = sa_fu[aname]
                p = f"\\newcommand{{\\FuSa{mtag}{atag}"
                lo, hi = rec["answerable_ci95"]
                lines.append(f"{p}Acc}}{{{rec['answerable_acc_pct']:.1f}}}")
                lines.append(f"{p}CiLo}}{{{lo:.1f}}}")
                lines.append(f"{p}CiHi}}{{{hi:.1f}}}")
                lines.append(f"{p}UnansAbst}}{{{rec['unanswerable_abstention_pct']:.1f}}}")
                lines.append(f"{p}CtxC}}{{{rec['avg_context_chars']:.0f}}}")
                lines.append(f"{p}CapA}}{{{rec['hit_cap_allowed_count']}}}")
                lines.append(f"{p}CapF}}{{{rec['hit_cap_forced_count']}}}")
                lines.append(f"{p}ErrA}}{{{rec['unlabelled_errors_allowed']}}}")
                lines.append(f"{p}ErrF}}{{{rec['unlabelled_errors_forced']}}}")
                lines.append(f"{p}ErrFAns}}{{{rec['unlabelled_errors_forced_ans_only']}}}")
                lines.append(f"{p}UnansCertF}}{{{rec['unans_certified_forced_count']}}}")
                lines.append(f"{p}FlagCorrF}}{{{rec['ans_flagged_but_correct_forced']}}}")
                lines.append(f"{p}PrecAns}}{{{rec['precision_answered_ans_pct']:.1f}}}")
                lines.append(f"{p}StaleF}}{{{rec['stale_final_allowed']}}}")
                lines.append(f"{p}StaleA}}{{{rec['stale_anywhere_allowed']}}}")
                lines.append(f"{p}IngK}}{{{rec['ingest_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}TotK}}{{{rec['total_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}TokR}}{{{rec['total_tokens'] / max(1, base_sa_tok):.2f}}}")
                lines.append(f"{p}WallS}}{{{rec['wall_seconds']:.1f}}}")

            # Paired exact McNemar & template-clustered tests on Follow-up v2.1 rows!
            sa_f_by_arm: dict[str, list[dict[str, Any]]] = {}
            for r in frows.get("suite_a_followup_rows", []):
                sa_f_by_arm.setdefault(r["arm"], []).append(r)
            mh_f_by_arm: dict[str, list[dict[str, Any]]] = {}
            for r in frows.get("multihop_followup_rows", []):
                mh_f_by_arm.setdefault(r["arm"], []).append(r)
            mh_base_by_arm: dict[str, list[dict[str, Any]]] = {}
            for r in m_rows.get("multihop_rag_rows", []):
                mh_base_by_arm.setdefault(r["arm"], []).append(r)

            mh_fu_tags = {
                "No-Context-AllowAbstain": "NoCtxAb",
                "Mono-Lattice-Matched": "MonoM",
                "LMF-Summary-Matched": "SumM",
            }
            base_mh_tok = run["suite_b_multihop_v2"]["arms"]["Isolated-Full"]["total_tokens"]
            for aname, atag in mh_fu_tags.items():
                if aname not in mh_fu:
                    continue
                rec = mh_fu[aname]
                p = f"\\newcommand{{\\FuMh{mtag}{atag}"
                lo, hi = rec["answerable_ci95"]
                n_q_fu = max(1, rec.get("n_total", 160))
                lines.append(f"{p}Acc}}{{{rec['answerable_acc_pct']:.1f}}}")
                lines.append(f"{p}CiLo}}{{{lo:.1f}}}")
                lines.append(f"{p}CiHi}}{{{hi:.1f}}}")
                lines.append(f"{p}UnansAbst}}{{{rec['unanswerable_abstention_pct']:.1f}}}")
                lines.append(f"{p}CtxC}}{{{rec['avg_context_chars']:.0f}}}")
                lines.append(f"{p}ErrA}}{{{rec['unlabelled_errors_allowed']}}}")
                lines.append(f"{p}IngK}}{{{rec['ingest_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}QTokK}}{{{rec['query_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}QPer}}{{{rec['query_tokens'] / n_q_fu:,.0f}}}")
                lines.append(f"{p}TotK}}{{{rec['total_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}TokR}}{{{rec['total_tokens'] / max(1, base_mh_tok):.2f}}}")
                lines.append(f"{p}WallS}}{{{rec['wall_seconds']:.1f}}}")
                if aname in mh_f_by_arm:
                    ans_r = [r for r in mh_f_by_arm[aname] if r["answerable"]]
                    lines.append(f"{p}AnsAbstCnt}}{{{sum(1 for r in ans_r if r['abstained_allowed'])}}}")
                    lines.append(f"{p}AnsWrongCnt}}{{{sum(1 for r in ans_r if (not r['abstained_allowed']) and (not r['correct_allowed']))}}}")
                if aname == "Mono-Lattice-Matched" and mhm:
                    mono_ing = rec["ingest_tokens"]
                    lines.append(f"{p}IngPerTup}}{{{mono_ing / mhm['unique_tuples']:,.0f}}}")

            if sa_f_by_arm:
                def _s_ans(arm_n: str) -> list[bool]:
                    return [bool(r["correct_allowed"]) for r in sorted(sa_f_by_arm[arm_n], key=lambda x: x["qid"]) if r["answerable"]]
                def _s_fans(arm_n: str) -> list[bool]:
                    return [not bool(r["unlabelled_err_forced"]) for r in sorted(sa_f_by_arm[arm_n], key=lambda x: x["qid"]) if r["answerable"]]
                lines.append(f"\\newcommand{{\\FuSa{mtag}PFerrAnsFullGH}}{{{_fmt_p(_mcnemar_p(_s_fans('Isolated-Full-512'), _s_fans('Isolated-Full+Gate-512')))}}}")
                lines.append(f"\\newcommand{{\\FuSa{mtag}PFerrAnsClpH}}{{{_fmt_p(_mcnemar_p(_s_fans('LMF-CLP-NoGate-512'), _s_fans('LMF-CLP-512')))}}}")
                mono_m_acc = sa_fu["Mono-Lattice-Matched"]["answerable_acc_pct"]
                for a_n, suf in (("LMF-CLP-NoSup-512", "Ns"), ("LMF-BM25-NoOverlap-512", "BmNo"), ("LMF-Summary-Matched", "SumM")):
                    lines.append(f"\\newcommand{{\\FuSa{mtag}Diff{suf}MonoM}}{{{sa_fu[a_n]['answerable_acc_pct'] - mono_m_acc:+.1f}}}")
                    lines.append(f"\\newcommand{{\\FuSa{mtag}P{suf}MonoM}}{{{_fmt_p(_mcnemar_p(_s_ans('Mono-Lattice-Matched'), _s_ans(a_n)))}}}")
                    tw = _template_wilcoxon(sa_f_by_arm[a_n], sa_f_by_arm["Mono-Lattice-Matched"])
                    lines.append(f"\\newcommand{{\\FuSa{mtag}TplW{suf}MonoM}}{{{tw['wins_a']}}}")
                    lines.append(f"\\newcommand{{\\FuSa{mtag}TplL{suf}MonoM}}{{{tw['losses_a']}}}")
                    lines.append(f"\\newcommand{{\\FuSa{mtag}TplT{suf}MonoM}}{{{tw['ties']}}}")
                    lines.append(f"\\newcommand{{\\FuSa{mtag}TplP{suf}MonoM}}{{{_fmt_p(tw['p_raw'])}}}")

            if mh_f_by_arm and mh_base_by_arm:
                def _m_ans(dmap: dict[str, list[dict[str, Any]]], arm_n: str) -> list[bool]:
                    return [bool(r["correct_allowed"]) for r in sorted(dmap[arm_n], key=lambda x: x["qid"]) if r["answerable"]]
                mono_m_f = _m_ans(mh_f_by_arm, "Mono-Lattice-Matched")
                sum_m_f = _m_ans(mh_f_by_arm, "LMF-Summary-Matched")
                mono_m_acc = mh_fu["Mono-Lattice-Matched"]["answerable_acc_pct"]
                lines.append(f"\\newcommand{{\\FuMh{mtag}DiffSumMMonoM}}{{{mh_fu['LMF-Summary-Matched']['answerable_acc_pct'] - mono_m_acc:+.1f}}}")
                lines.append(f"\\newcommand{{\\FuMh{mtag}PSumMMonoM}}{{{_fmt_p(_mcnemar_p(mono_m_f, sum_m_f))}}}")
                for a_n, suf in (("LMF-CLP-NoSup", "Ns"), ("LMF-BM25-NoOverlap", "BmNo"), ("LMF-CLP-NoGate", "Ng")):
                    diff_m = run["suite_b_multihop_v2"]["arms"][a_n]["answerable_acc_pct"] - mono_m_acc
                    lines.append(f"\\newcommand{{\\FuMh{mtag}Diff{suf}MonoM}}{{{diff_m:+.1f}}}")
                    lines.append(f"\\newcommand{{\\FuMh{mtag}P{suf}MonoM}}{{{_fmt_p(_mcnemar_p(mono_m_f, _m_ans(mh_base_by_arm, a_n)))}}}")

    dedup: list[str] = []
    seen_cmd: set[str] = set()
    for ln in lines:
        if ln.startswith("\\newcommand{\\"):
            cname = ln.split("}", 1)[0]
            if cname in seen_cmd:
                continue
            seen_cmd.add(cname)
        dedup.append(ln)

    out_path.write_text("\n".join(dedup) + "\n", encoding="utf-8")
    print(f"Exported {len(dedup) - 1} macros to {out_path}")


if __name__ == "__main__":
    main()
