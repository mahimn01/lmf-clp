"""Export verified LaTeX macros from committed JSON artifacts (Exp1 + Exp2 v3 H100 bf16 + v2 audit trail).

Every statistic cited in prose or tables is auto-generated from primary JSON files (zero hand-typed numbers,
zero cross-arm p-value attribution).
"""

from __future__ import annotations

import json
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
    nd = b01 + b10
    if nd == 0:
        return 1.0
    return float(sp_stats.binomtest(min(b01, b10), nd, 0.5, alternative="two-sided").pvalue)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    exp1 = json.loads((root / "experiments" / "results" / "exp1_codeowners_results.json").read_text(encoding="utf-8"))
    exp3 = json.loads((root / "experiments" / "results" / "exp2_v3_h100_bf16_results.json").read_text(encoding="utf-8"))
    rows3 = json.loads((root / "experiments" / "results" / "exp2_v3_h100_bf16_results_rows.json").read_text(encoding="utf-8"))
    rows3_by_m = {r["model_id"]: r for r in rows3}
    out_path = root / "paper" / "v3_metrics.tex"

    lines = ["% Auto-generated from primary JSON artifacts (Exp1 + Exp2 v3 H100 bf16) -- DO NOT EDIT BY HAND"]

    # Source line counts & test count
    core_files = ("acl.py", "store.py", "bm25.py", "ledger.py", "verify.py", "mlx_engine.py")
    core_lines = sum(len((root / "src" / "lmf_clp" / f).read_text(encoding="utf-8").splitlines()) for f in core_files)
    all_src_lines = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in (root / "src" / "lmf_clp").glob("*.py"))
    lines.append(f"\\newcommand{{\\srcCoreLines}}{{{core_lines:,}}}")
    lines.append(f"\\newcommand{{\\srcAllLines}}{{{all_src_lines:,}}}")

    # Exp1 repository macros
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
        lines.append(f"{p}EvalFiles}}{{{r['evaluated_distinct_files']}}}")
        lines.append(f"{p}RawFiles}}{{{r['raw_distinct_files']}}}")
        lines.append(f"{p}ExpCov}}{{{r.get('explicit_rule_file_cov_pct', 100.0):.1f}}}")
        lines.append(f"{p}RMin}}{{{r.get('rmin_retention_weighted_pct', 100.0):.1f}}}")
        lines.append(f"{p}MeanK}}{{{r['mean_k']:.2f}}}")
        lines.append(f"{p}RhoStarPct}}{{{100.0 * r.get('rho_breakeven', 0.0):.1f}}}")
        lines.append(f"{p}MedDoc}}{{{int(r['median_doc_audience'])}}}")
        lines.append(f"{p}MedMeet}}{{{int(r['median_meet_audience'])}}}")
        lines.append(f"{p}EmptyMeet}}{{{r['empty_meet_pr_pct']:.1f}}}")
        lines.append(f"{p}EmptyW}}{{{r.get('empty_meet_weighted_pct', 0.0):.1f}}}")
        lines.append(f"{p}MonoW}}{{{r['mono_narrow_weighted_pct']:.1f}}}")
        lines.append(f"{p}MOne}}{{{r['doc_floor_m1_weighted_pct']:.1f}}}")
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

    native_repos = [r for r in exp1["repositories"] if r["mode"] in ("github_codeowners_native", "prow_owners_inherited")]
    max_bot_rmin = max(abs(r["rmin_retention_weighted_pct"] - r["human_only_rmin_weighted_pct"]) for r in native_repos)
    lines.append(f"\\newcommand{{\\rpMaxBotDeltaRMin}}{{{max_bot_rmin:.1f}}}")

    k8 = exp1["k8s_inheritance_audit"]
    stops = dict(k8["top_stop_points"])
    lines.append(f"\\newcommand{{\\kEightTotalSlots}}{{{k8['total_file_slots']}}}")
    lines.append(f"\\newcommand{{\\kEightRootSlots}}{{{k8['root_reach_slots']}}}")
    lines.append(f"\\newcommand{{\\kEightRootPct}}{{{k8['root_reach_pct']:.1f}}}")
    lines.append(f"\\newcommand{{\\kEightPkgStops}}{{{stops.get('pkg/OWNERS', 0)}}}")
    lines.append(f"\\newcommand{{\\kEightStgStops}}{{{stops.get('staging/OWNERS', 0)}}}")
    lines.append(f"\\newcommand{{\\kEightTestStops}}{{{stops.get('test/OWNERS', 0)}}}")
    lines.append(f"\\newcommand{{\\kEightEmptyRootUnchanged}}{{{k8['empty_root_unchanged_prs']}}}")
    lines.append(f"\\newcommand{{\\kEightEmptyRootChanged}}{{{k8['empty_root_changed_due_to_unowned_file_prs']}}}")
    lines.append(f"\\newcommand{{\\kEightCommonSubtree}}{{{k8['common_approvers_across_top_subtrees']}}}")

    rt = exp1["microbenchmarks"]["refusal_timing_3000_probes"]
    lines.append(f"\\newcommand{{\\rtHotUs}}{{{rt['hot_cached']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtColdUs}}{{{rt['cold_uncached']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtMissUs}}{{{rt['missing_doc']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdDiffNs}}{{{rt['hot_vs_cold']['diff_ns']:.1f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdT}}{{{rt['hot_vs_cold']['welch_t']:.2f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdP}}{{{rt['hot_vs_cold']['p_value']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdMI}}{{{rt['hot_vs_cold']['mi_bits']:.4f}}}")
    lines.append(f"\\newcommand{{\\rtMissDiffNs}}{{{abs(rt['missing_vs_cold']['diff_ns']):.1f}}}")
    miss_p = float(rt["missing_vs_cold"]["p_value"])
    lines.append(f"\\newcommand{{\\rtMissP}}{{{_fmt_p(miss_p)}}}")

    ch = exp1["microbenchmarks"]["org_10k_churn"]
    lines.append(f"\\newcommand{{\\chGlobalPct}}{{{ch['global_epoch']['o1_renewal_pct']:.1f}}}")
    lines.append(f"\\newcommand{{\\chScopedPct}}{{{ch['scoped_pair_epoch']['o1_renewal_pct']:.1f}}}")
    lines.append(f"\\newcommand{{\\chScopedEntitled}}{{{ch['scoped_pair_epoch']['still_entitled']}}}")
    lines.append(f"\\newcommand{{\\chScopedRenewals}}{{{ch['scoped_pair_epoch']['o1_renewals']}}}")

    # Exp2 v3 (H100 bf16, 11 arms) macros
    lines.append(f"\\newcommand{{\\vThreeElapsedMin}}{{{exp3.get('elapsed_total_seconds', 0.0) / 60.0:.1f}}}")
    model_tags = {"Qwen/Qwen3.5-4B": "FourB", "Qwen/Qwen3.5-9B": "NineB"}
    arm_tags = {
        "No-Context": "NoCtx",
        "No-Context-AllowAbstain": "NoCtxAb",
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

    for run in exp3["runs"]:
        mid = run["model_id"]
        mtag = model_tags[mid]
        lines.append(f"\\newcommand{{\\sha{mtag}}}{{{run['commit_sha'][:8]}}}")
        lines.append(f"\\newcommand{{\\elapsed{mtag}Min}}{{{run['elapsed_seconds'] / 60.0:.1f}}}")

        mhm = run["multihop_rag_meta"]
        lines.append(f"\\newcommand{{\\mhDocCount}}{{{mhm['selected_articles']}}}")
        lines.append(f"\\newcommand{{\\mhUniqueTuples}}{{{mhm['unique_tuples']}}}")
        lines.append(f"\\newcommand{{\\mhQualPool}}{{{mhm['qualifying_answerable_pool']}}}")
        lines.append(f"\\newcommand{{\\mhMaxArtFreq}}{{{mhm['max_observed_article_freq_ans']}}}")
        lines.append(f"\\newcommand{{\\mhAlwaysYes}}{{{mhm['always_yes_acc_pct']:.1f}}}")

        sup = run["supersession_audit"]
        lines.append(f"\\newcommand{{\\sup{mtag}PmTotal}}{{{sup['suite_a_postmortems_total']}}}")
        lines.append(f"\\newcommand{{\\sup{mtag}PmExact}}{{{sup['suite_a_exact_p2p4_to_p6']}}}")
        lines.append(f"\\newcommand{{\\sup{mtag}PmEmptyAct}}{{{sup['suite_a_empty_active']}}}")
        lines.append(f"\\newcommand{{\\sup{mtag}MhTotal}}{{{sup['multihop_articles_total']}}}")
        lines.append(f"\\newcommand{{\\sup{mtag}MhFlagged}}{{{sup['multihop_articles_flagged_superseded']}}}")

        m_rows = rows3_by_m[mid]
        for skey, stag, rkey in (
            ("suite_a_v3", "Sa", "suite_a_rows"),
            ("suite_b_multihop_v3", "Mh", "multihop_rag_rows"),
        ):
            sdata = run[skey]
            by_arm: dict[str, list[dict[str, Any]]] = {}
            for r in m_rows[rkey]:
                by_arm.setdefault(r["arm"], []).append(r)

            for aname, atag in arm_tags.items():
                rec = sdata["arms"][aname]
                p = f"\\newcommand{{\\{stag}{mtag}{atag}"
                lo, hi = rec["answerable_ci95"]
                lines.append(f"{p}Acc}}{{{rec['answerable_acc_pct']:.1f}}}")
                lines.append(f"{p}CiLo}}{{{lo:.1f}}}")
                lines.append(f"{p}CiHi}}{{{hi:.1f}}}")
                lines.append(f"{p}PrecAns}}{{{rec['precision_answered_ans_pct']:.1f}}}")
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
                lines.append(f"{p}UnansCertF}}{{{rec['unans_certified_forced_count']}}}")
                lines.append(f"{p}FlagCorrF}}{{{rec['ans_flagged_but_correct_forced']}}}")
                lines.append(f"{p}CtxC}}{{{rec['avg_context_chars']:.0f}}}")
                lines.append(f"{p}IngK}}{{{rec['ingest_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}QTokK}}{{{rec['query_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}TotK}}{{{rec['total_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}QTokR}}{{{rec['query_token_ratio']:.2f}}}")
                lines.append(f"{p}TokR}}{{{rec['token_ratio']:.2f}}}")
                lines.append(f"{p}WallS}}{{{rec['wall_seconds']:.1f}}}")
                for cat_k, cat_v in rec["by_category"].items():
                    ctag = "".join(w.title() for w in cat_k.split("_")).replace("2", "Two").replace("3", "Three")
                    lines.append(f"{p}Cat{ctag}}}{{{cat_v['acc_pct']:.1f}}}")
                if aname == "LMF-CLP":
                    lines.append(f"{p}IsoIngK}}{{{rec['isolated_clp_ingest_tokens'] / 1000.0:.1f}}}")
                    lines.append(f"{p}IngSpeedupX}}{{{rec['ingest_sharing_speedup_x']:.1f}}}")

                arows = by_arm[aname]
                ans_r = [r for r in arows if r["answerable"]]
                unans_r = [r for r in arows if not r["answerable"]]
                ans_c_cnt = sum(1 for r in ans_r if r["correct_allowed"])
                unans_a_cnt = sum(1 for r in unans_r if r["abstained_allowed"])
                lines.append(f"{p}AnsCorrCnt}}{{{ans_c_cnt}}}")
                lines.append(f"{p}AnsAbstCnt}}{{{sum(1 for r in ans_r if r['abstained_allowed'])}}}")
                lines.append(f"{p}AnsWrongCnt}}{{{sum(1 for r in ans_r if (not r['abstained_allowed']) and (not r['correct_allowed']))}}}")
                lines.append(f"{p}JointAcc}}{{{100.0 * (ans_c_cnt + unans_a_cnt) / max(1, len(arows)):.1f}}}")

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
                    nsum = 0
                    for gk, gsuf in named_keys:
                        val = int(gfin.get(gk, 0))
                        nsum += val
                        lines.append(f"{p}{gsuf}}}{{{val}}}")
                    lines.append(f"{p}GOther}}{{{int(sum(gfin.values()) - nsum)}}}")

            # Exact paired differences vs Mono-Lattice (eliminating hand arithmetic in prose!)
            mono_acc = sdata["arms"]["Mono-Lattice"]["answerable_acc_pct"]
            for an, suf in (("LMF-CLP-NoSup", "Ns"), ("LMF-BM25-NoOverlap", "BmNo"), ("LMF-BM25", "Bm"), ("LMF-Summary", "Sum"), ("LMF-CLP-NoGate", "Ng")):
                diff = sdata["arms"][an]["answerable_acc_pct"] - mono_acc
                lines.append(f"\\newcommand{{\\{stag}{mtag}Diff{suf}Mono}}{{{diff:+.1f}}}")

            # Holm & raw p-values for EVERY named arm
            ph, pr = sdata["p_holm"], sdata["p_raw"]
            p_map = {
                "PAccNgNs": "acc_clpng_vs_nosup",
                "PAccNsBmNo": "acc_nosup_vs_bm25no",
                "PAccBmNoBm": "acc_bm25no_vs_bm25",
                "PAccNgBm": "acc_clpng_vs_bm25",
                "PAccNgMono": "acc_clpng_vs_mono",
                "PAccNsMono": "acc_nosup_vs_mono",
                "PAccBmNoMono": "acc_bm25no_vs_mono",
                "PAccSumMono": "acc_sum_vs_mono",
                "PAccNgFull": "acc_clpng_vs_full",
                "PFerrClpNg": "ferr_clp_vs_nogate",
                "PFerrFullG": "ferr_fullgate_vs_full",
                "PFerrAnsClpNg": "ferr_ans_clp_vs_nogate",
                "PFerrAnsFullG": "ferr_ans_fullgate_vs_full",
            }
            for msuf, pk in p_map.items():
                if pk in ph:
                    lines.append(f"\\newcommand{{\\{stag}{mtag}{msuf}}}{{{_fmt_p(ph[pk])}}}")
                if pk in pr:
                    lines.append(f"\\newcommand{{\\{stag}{mtag}Raw{msuf}}}{{{_fmt_p(pr[pk])}}}")

            tt = sdata.get("template_clustered_tests", {})
            for tk, tsuf in (
                ("clpng_vs_nosup", "NgNs"),
                ("nosup_vs_bm25no", "NsBmNo"),
                ("bm25no_vs_bm25", "BmNoBm"),
                ("clpng_vs_mono", "NgMono"),
                ("nosup_vs_mono", "NsMono"),
                ("bm25no_vs_mono", "BmNoMono"),
                ("sum_vs_mono", "SumMono"),
                ("clpng_vs_full", "NgFull"),
            ):
                if tk in tt:
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplW{tsuf}}}{{{tt[tk]['wins_a']}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplL{tsuf}}}{{{tt[tk]['losses_a']}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplT{tsuf}}}{{{tt[tk]['ties']}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplP{tsuf}}}{{{_fmt_p(tt[tk]['p_wilcoxon_holm'])}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplRawP{tsuf}}}{{{_fmt_p(tt[tk]['p_wilcoxon_raw'])}}}")

            if skey == "suite_b_multihop_v3":
                n_q = sdata["arms"]["Mono-Lattice"]["n_total"]
                n_tup = mhm["unique_tuples"]
                mono_r = sdata["arms"]["Mono-Lattice"]
                lines.append(f"\\newcommand{{\\Mh{mtag}MonoIngPerTup}}{{{mono_r['ingest_tokens'] / n_tup:,.0f}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}MonoQPer}}{{{mono_r['query_tokens'] / n_q:,.0f}}}")
                for cname, csuf in (("LMF-BM25-NoOverlap", "BmNo"), ("LMF-CLP-NoSup", "ClpNs"), ("LMF-Summary", "Sum")):
                    lines.append(f"\\newcommand{{\\Mh{mtag}{csuf}QPer}}{{{sdata['arms'][cname]['query_tokens'] / n_q:,.0f}}}")
                nc_ok = {r["qid"] for r in by_arm["No-Context"] if r["answerable"] and r["correct_allowed"]}
                ovs, lost_absts, lost_wrongs = [], [], []
                for ra in ("LMF-BM25", "LMF-BM25-NoOverlap", "LMF-CLP-NoSup", "LMF-CLP-NoGate"):
                    ra_ans = [r for r in by_arm[ra] if r["answerable"] and r["qid"] in nc_ok]
                    ovs.append(sum(1 for r in ra_ans if r["correct_allowed"]))
                    lost_absts.append(sum(1 for r in ra_ans if r["abstained_allowed"]))
                    lost_wrongs.append(sum(1 for r in ra_ans if (not r["correct_allowed"]) and (not r["abstained_allowed"])))
                lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxOverlapMin}}{{{min(ovs)}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxOverlapMax}}{{{max(ovs)}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxLostAbstMin}}{{{min(lost_absts)}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxLostAbstMax}}{{{max(lost_absts)}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxLostWrongMin}}{{{min(lost_wrongs)}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxLostWrongMax}}{{{max(lost_wrongs)}}}")
                full_ns_diff = sdata["arms"]["Isolated-Full"]["answerable_acc_pct"] - sdata["arms"]["LMF-CLP-NoSup"]["answerable_acc_pct"]
                lines.append(f"\\newcommand{{\\Mh{mtag}DiffFullNs}}{{{full_ns_diff:+.1f}}}")
            elif skey == "suite_a_v3":
                full_ns_diff = sdata["arms"]["Isolated-Full"]["answerable_acc_pct"] - sdata["arms"]["LMF-CLP-NoSup"]["answerable_acc_pct"]
                lines.append(f"\\newcommand{{\\Sa{mtag}DiffFullNs}}{{{full_ns_diff:+.1f}}}")
                # Uncapped answerable forced errors for Isolated-Full vs Isolated-Full+Gate at cap 512
                rf3 = {r["qid"]: r for r in by_arm["Isolated-Full"] if r["answerable"]}
                rg3 = {r["qid"]: r for r in by_arm["Isolated-Full+Gate"] if r["answerable"]}
                q3s = sorted(set(rf3) & set(rg3))
                u3 = [q for q in q3s if (not rf3[q]["hit_cap_forced"]) and (not rg3[q]["hit_cap_forced"])]
                u3_f = sum(1 for q in u3 if rf3[q]["unlabelled_err_forced"])
                u3_g = sum(1 for q in u3 if rg3[q]["unlabelled_err_forced"])
                p_u3 = _mcnemar_p([not rf3[q]["unlabelled_err_forced"] for q in u3], [not rg3[q]["unlabelled_err_forced"] for q in u3])
                lines.append(f"\\newcommand{{\\Sa{mtag}UncapFullErrFAns}}{{{u3_f}}}")
                lines.append(f"\\newcommand{{\\Sa{mtag}UncapFullGErrFAns}}{{{u3_g}}}")
                lines.append(f"\\newcommand{{\\Sa{mtag}UncapFullErrP}}{{{_fmt_p(p_u3)}}}")

    # Historical v2 cap-210 audit macro (for honest H1 refutation in Appendix C & Finding 4)
    v2_rows_p = root / "experiments" / "results" / "exp2_v2_overhaul_results_rows.json"
    if v2_rows_p.exists():
        v2_rows = json.loads(v2_rows_p.read_text(encoding="utf-8"))
        for mr in v2_rows:
            if "9B" in mr["model_id"]:
                by_a2: dict[str, list[dict[str, Any]]] = {}
                for r in mr["suite_a_rows"]:
                    by_a2.setdefault(r["arm"], []).append(r)
                rf = {r["qid"]: r for r in by_a2["Isolated-Full"] if r["answerable"]}
                rg = {r["qid"]: r for r in by_a2["Isolated-Full+Gate"] if r["answerable"]}
                qs = sorted(set(rf) & set(rg))
                uncap = [q for q in qs if (not rf[q]["hit_cap_forced"]) and (not rg[q]["hit_cap_forced"])]
                uf_e = sum(1 for q in uncap if rf[q]["unlabelled_err_forced"])
                ug_e = sum(1 for q in uncap if rg[q]["unlabelled_err_forced"])
                p_u = _mcnemar_p([not rf[q]["unlabelled_err_forced"] for q in uncap], [not rg[q]["unlabelled_err_forced"] for q in uncap])
                lines.append(f"\\newcommand{{\\vTwoNineBFullErrFAns}}{{{sum(1 for q in qs if rf[q]['unlabelled_err_forced'])}}}")
                lines.append(f"\\newcommand{{\\vTwoNineBFullGErrFAns}}{{{sum(1 for q in qs if rg[q]['unlabelled_err_forced'])}}}")
                lines.append(f"\\newcommand{{\\vTwoNineBFullCapF}}{{{sum(1 for r in by_a2['Isolated-Full'] if r['hit_cap_forced'])}}}")
                lines.append(f"\\newcommand{{\\vTwoNineBUncapFullErr}}{{{uf_e}}}")
                lines.append(f"\\newcommand{{\\vTwoNineBUncapFullGErr}}{{{ug_e}}}")
                lines.append(f"\\newcommand{{\\vTwoNineBUncapP}}{{{_fmt_p(p_u)}}}")

    # v4 diagnostic controls (untruncated matched-prompt, cross-model swap, compact short dossier)
    v4_p = root / "experiments" / "results" / "exp2_v4_controls_h100_bf16.json"
    v4_rows_p = root / "experiments" / "results" / "exp2_v4_controls_rows.json"
    if v4_p.exists() and v4_rows_p.exists():
        v4 = json.loads(v4_p.read_text(encoding="utf-8"))
        v4_rows = json.loads(v4_rows_p.read_text(encoding="utf-8"))
        lines.append(f"\\newcommand{{\\vFourVllmVer}}{{{v4['vllm_version']}}}")
        lines.append(f"\\newcommand{{\\vFourTorchVer}}{{{v4['torch_version']}}}")
        v4_arm_tags = {
            "LMF-Summary-Untrunc": "SumU",
            "Mono-Lattice-Untrunc": "MonoU",
            "Mono-Lattice-Short": "MonoS",
            "CrossSwap-Mono-9BWrite": "SwapMono",
            "CrossSwap-Sum-9BWrite": "SwapSum",
            "CrossSwap-Mono-4BWrite": "SwapMono",
            "CrossSwap-Sum-4BWrite": "SwapSum",
        }
        v3_mh_by_m = {mid: mr["multihop_rag_rows"] for mid, mr in rows3_by_m.items()}
        v3_runs_by_m = {r["model_id"]: r["suite_b_multihop_v3"]["arms"] for r in exp3["runs"]}
        for mid, mtag in (("Qwen/Qwen3.5-4B", "FourB"), ("Qwen/Qwen3.5-9B", "NineB")):
            full_tok = v3_runs_by_m[mid]["Isolated-Full"]["total_tokens"]
            ns_vec = [r["correct_allowed"] for r in v3_mh_by_m[mid] if r["arm"] == "LMF-CLP-NoSup" and r["answerable"]]
            bm_vec = [r["correct_allowed"] for r in v3_mh_by_m[mid] if r["arm"] == "LMF-BM25-NoOverlap" and r["answerable"]]
            ns_acc = v3_runs_by_m[mid]["LMF-CLP-NoSup"]["answerable_acc_pct"]
            bm_acc = v3_runs_by_m[mid]["LMF-BM25-NoOverlap"]["answerable_acc_pct"]
            for aname, rec in v4["arms"][mid].items():
                atag = v4_arm_tags[aname]
                p = f"\\newcommand{{\\vFour{mtag}{atag}"
                lo, hi = rec["answerable_ci95"]
                lines.append(f"{p}Acc}}{{{rec['answerable_acc_pct']:.1f}}}")
                lines.append(f"{p}CiLo}}{{{lo:.1f}}}")
                lines.append(f"{p}CiHi}}{{{hi:.1f}}}")
                lines.append(f"{p}C}}{{{rec['correct_ans']}}}")
                lines.append(f"{p}A}}{{{rec['abstained_ans']}}}")
                lines.append(f"{p}W}}{{{rec['wrong_ans']}}}")
                lines.append(f"{p}Joint}}{{{rec['joint_160_acc_pct']:.1f}}}")
                lines.append(f"{p}CtxC}}{{{rec['avg_context_chars']:.0f}}}")
                lines.append(f"{p}IngCap}}{{{rec['ingest_cap_hits']}}}")
                lines.append(f"{p}IngCalls}}{{{rec['ingest_calls']}}}")
                lines.append(f"{p}TotK}}{{{rec['total_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}TokR}}{{{rec['total_tokens'] / max(1, full_tok):.2f}}}")
                lines.append(f"{p}DiffNs}}{{{ns_acc - rec['answerable_acc_pct']:+.1f}}}")
                lines.append(f"{p}DiffBmNo}}{{{bm_acc - rec['answerable_acc_pct']:+.1f}}}")
                av = [r["correct_allowed"] for r in v4_rows[mid][aname] if r["answerable"]]
                lines.append(f"{p}PNs}}{{{_fmt_p(_mcnemar_p(ns_vec, av))}}}")
                lines.append(f"{p}PBmNo}}{{{_fmt_p(_mcnemar_p(bm_vec, av))}}}")
            # Internal v4 paired tests
            t_v4 = v4["tests"][mid]
            for pk, suf in (
                ("sum_untrunc_vs_mono_untrunc", "SumVsMono"),
                ("mono_untrunc_vs_mono_short", "MonoUVsS"),
                ("mono_self_vs_mono_cross_writer", "MonoCross"),
                ("sum_self_vs_sum_cross_writer", "SumCross"),
            ):
                lines.append(f"\\newcommand{{\\vFour{mtag}PRaw{suf}}}{{{_fmt_p(t_v4['p_raw'][pk])}}}")
                lines.append(f"\\newcommand{{\\vFour{mtag}PHolm{suf}}}{{{_fmt_p(t_v4['p_holm'][pk])}}}")

    dedup: list[str] = []
    seen: set[str] = set()
    for ln in lines:
        if ln.startswith("\\newcommand{\\"):
            cname = ln.split("}", 1)[0]
            if cname in seen:
                continue
            seen.add(cname)
        dedup.append(ln)

    out_path.write_text("\n".join(dedup) + "\n", encoding="utf-8")
    print(f"Exported {len(dedup) - 1} verified v3 macros to {out_path}")


if __name__ == "__main__":
    main()
