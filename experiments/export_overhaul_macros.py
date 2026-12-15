"""Export verified LaTeX macros from exp1_codeowners_results.json and exp2_overhaul_results.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _fmt_p(p: float) -> str:
    if p <= 0.0 or p < 1e-15:
        return "< 10^{-15}"
    if p < 1e-3:
        s = f"{p:.1e}"
        mant_s, exp_s = s.split("e")
        return f"= {float(mant_s):.1f} \\times 10^{{{int(exp_s)}}}"
    return f"= {p:.3f}"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    exp1_path = root / "experiments" / "results" / "exp1_codeowners_results.json"
    exp2_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else (root / "experiments" / "results" / "exp2_overhaul_results.json")
    )
    out_path = Path(sys.argv[2]) if len(sys.argv[2:]) >= 1 else (root / "paper" / "stageb_metrics.tex")

    exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))

    lines = ["% Auto-generated from committed JSON artifacts -- DO NOT EDIT BY HAND"]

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
        lines.append(f"{p}MedDoc}}{{{int(r['median_doc_audience'])}}}")
        lines.append(f"{p}MedMeet}}{{{int(r['median_meet_audience'])}}}")
        lines.append(f"{p}EmptyMeet}}{{{r['empty_meet_pr_pct']:.1f}}}")
        lines.append(f"{p}MonoW}}{{{r['mono_narrow_weighted_pct']:.1f}}}")
        lines.append(f"{p}MonoU}}{{{r['mono_narrow_unweighted_pr_pct']:.1f}}}")
        lines.append(f"{p}CoverW}}{{{r['cover_narrow_weighted_pct']:.1f}}}")
        lines.append(f"{p}MOne}}{{{r['doc_floor_m1_weighted_pct']:.1f}}}")
        lines.append(f"{p}MTwo}}{{{r['lmf_m2_weighted_pct_by_rho']['0.15']:.1f}}}")
        lines.append(f"{p}WMonoZero}}{{{r['work_ratio_vs_mono_by_rho']['0.00']:.2f}}}")
        lines.append(f"{p}WMonoRho}}{{{r['work_ratio_vs_mono_by_rho']['0.15']:.2f}}}")

    rt = exp1["microbenchmarks"]["refusal_timing_3000_probes"]
    lines.append(f"\\newcommand{{\\rtHotUs}}{{{rt['hot_cached']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtColdUs}}{{{rt['cold_uncached']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtMissUs}}{{{rt['missing_doc']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdDiffNs}}{{{abs(rt['hot_vs_cold']['diff_ns']):.0f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdT}}{{{abs(rt['hot_vs_cold']['welch_t']):.2f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdP}}{{{rt['hot_vs_cold']['p_value']:.2f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdMI}}{{{rt['hot_vs_cold']['mi_bits']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtMissDiffNs}}{{{abs(rt['missing_vs_cold']['diff_ns']):.0f}}}")

    ch = exp1["microbenchmarks"]["org_10k_churn"]
    lines.append(f"\\newcommand{{\\chGlobalPct}}{{{ch['global_epoch']['o1_renewal_pct']:.1f}}}")
    lines.append(f"\\newcommand{{\\chScopedPct}}{{{ch['scoped_pair_epoch']['o1_renewal_pct']:.1f}}}")

    model_tags = {
        "mlx-community/Qwen3.5-4B-4bit": "FourB",
        "mlx-community/Qwen3.5-9B-4bit": "NineB",
    }
    arm_tags = {
        "Isolated-Full": "Full",
        "Isolated-Full+Gate": "FullG",
        "Mono-Lattice": "Mono",
        "LMF-Summary": "Sum",
        "LMF-BM25": "Bm",
        "LMF-CLP-NoGate": "ClpNg",
        "LMF-CLP": "Clp",
    }
    for run in exp2["runs"]:
        mtag = model_tags.get(run["model_id"])
        if not mtag:
            continue
        lines.append(f"\\newcommand{{\\sha{mtag}}}{{{run['commit_sha'][:8]}}}")
        lines.append(f"\\newcommand{{\\mhDocCount}}{{{run['multihop_rag_article_count']}}}")
        sa_key = "suite_a_5seed" if "suite_a_5seed" in run else "suite_a_3seed"
        for skey, stag in ((sa_key, "Sa"), ("suite_b_multihop_rag", "Mh")):
            sdata = run[skey]
            for aname, atag in arm_tags.items():
                rec = sdata["arms"][aname]
                p = f"\\newcommand{{\\{stag}{mtag}{atag}"
                lo, hi = rec["answerable_ci95"]
                q_tok = rec.get("query_tokens", rec["total_tokens"] - rec["ingest_tokens"])
                q_tok_r = rec.get("query_token_ratio", rec["token_ratio"])
                ctx_c = rec.get("avg_context_chars", 0.0)
                lines.append(f"{p}Acc}}{{{rec['answerable_acc_pct']:.1f}}}")
                lines.append(f"{p}CiLo}}{{{lo:.1f}}}")
                lines.append(f"{p}CiHi}}{{{hi:.1f}}}")
                lines.append(f"{p}UnansAbst}}{{{rec['unanswerable_abstention_pct']:.1f}}}")
                lines.append(f"{p}Cov}}{{{rec['coverage_allowed_pct']:.1f}}}")
                lines.append(f"{p}Stale}}{{{rec['stale_errors_allowed']}}}")
                lines.append(f"{p}ErrA}}{{{rec['unlabelled_errors_allowed']}}}")
                lines.append(f"{p}ErrF}}{{{rec['unlabelled_errors_forced']}}}")
                lines.append(f"{p}LabF}}{{{rec['labelled_guesses_forced']}}}")
                lines.append(f"{p}CtxC}}{{{ctx_c:.0f}}}")
                lines.append(f"{p}IngK}}{{{rec['ingest_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}QTokK}}{{{q_tok / 1000.0:.1f}}}")
                lines.append(f"{p}TotK}}{{{rec['total_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}QTokR}}{{{q_tok_r:.2f}}}")
                lines.append(f"{p}TokR}}{{{rec['token_ratio']:.2f}}}")
                lines.append(f"{p}WallS}}{{{rec['wall_seconds']:.1f}}}")
                lines.append(f"{p}WallR}}{{{rec['wall_ratio']:.2f}}}")
                for cat_k, cat_v in rec["by_category"].items():
                    ctag = "".join(w.title() for w in cat_k.split("_")).replace("2", "Two").replace("3", "Three")
                    lines.append(f"{p}Cat{ctag}}}{{{cat_v['acc_pct']:.1f}}}")
                if aname == "LMF-CLP":
                    lines.append(f"{p}IsoIngK}}{{{rec['isolated_clp_ingest_tokens'] / 1000.0:.1f}}}")
                    lines.append(f"{p}IsoTotK}}{{{rec['isolated_clp_total_tokens'] / 1000.0:.1f}}}")
                    lines.append(f"{p}IsoTokR}}{{{rec['isolated_clp_token_ratio']:.2f}}}")
                    lines.append(f"{p}IngSpeedupX}}{{{rec['ingest_sharing_speedup_x']:.1f}}}")

            ph = sdata["p_holm"]
            lines.append(f"\\newcommand{{\\{stag}{mtag}PAccNgFull}}{{{_fmt_p(ph['acc_clp_nogate_vs_full'])}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}PAccNgBm}}{{{_fmt_p(ph['acc_clp_nogate_vs_bm25'])}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}PAccNgSum}}{{{_fmt_p(ph['acc_clp_nogate_vs_summary'])}}}")
            if "acc_clp_nogate_vs_mono" in ph:
                lines.append(f"\\newcommand{{\\{stag}{mtag}PAccNgMono}}{{{_fmt_p(ph['acc_clp_nogate_vs_mono'])}}}")
            if "acc_bm25_vs_mono" in ph:
                lines.append(f"\\newcommand{{\\{stag}{mtag}PAccBmMono}}{{{_fmt_p(ph['acc_bm25_vs_mono'])}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}PFerrClpNg}}{{{_fmt_p(ph['ferr_clp_vs_nogate'])}}}")
            lines.append(f"\\newcommand{{\\{stag}{mtag}PFerrFullG}}{{{_fmt_p(ph['ferr_fullgate_vs_full'])}}}")

    # Remove duplicate \mhDocCount if two models ran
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
