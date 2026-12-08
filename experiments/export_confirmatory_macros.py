"""Export verified Stage B (seed=20261206), Confirmatory (seed=20261208), Stress-60, and Exp 1 macros."""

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
    conf_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else (root / "experiments" / "results" / "exp2_confirmatory_s20261208.json")
    )
    orig_path = root / "experiments" / "results" / "exp2_stageb_amended.json"
    exp1_path = root / "experiments" / "results" / "exp1_real_trace.json"
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else (root / "paper" / "stageb_metrics.tex")

    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    orig = json.loads(orig_path.read_text(encoding="utf-8"))
    exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))

    lines = ["% Auto-generated from committed JSON results -- DO NOT EDIT BY HAND"]

    model_tags = {
        "mlx-community/Qwen3.5-4B-4bit": "FourB",
        "mlx-community/Qwen3.5-9B-4bit": "NineB",
    }

    # 1. Historical seed=20261206 macros (\sb...) for Appendix / audit table
    orig_arms = {
        "Isolated-Full": "Iso",
        "Mono-Lattice": "Mono",
        "LMF-Summary": "Sum",
        "LMF-CLP-NoGate": "NoGate",
        "LMF-CLP": "Clp",
    }
    for run in orig["runs"]:
        mtag = model_tags[run["model_id"]]
        for arm_name, atag in orig_arms.items():
            rec = run["arms"][arm_name]
            p = f"\\newcommand{{\\sb{mtag}{atag}"
            lines.append(f"{p}AnsAcc}}{{{rec['answerable_acc_pct']:.1f}}}")
            lines.append(f"{p}ErrAllow}}{{{rec['unlabelled_errors_allowed']}}}")
            lines.append(f"{p}ErrForced}}{{{rec['unlabelled_errors_forced']}}}")
            lines.append(f"{p}TokRaw}}{{{rec['total_llm_tokens']:,}}}")
            lines.append(f"{p}TokRatio}}{{{rec['token_ratio_vs_isolated']:.2f}}}")
            lines.append(f"{p}WallS}}{{{rec['wall_seconds']:.1f}}}")

    # 2. Fresh confirmatory seed=20261208 Core-144 macros (\cf...)
    conf_arms = {
        "Isolated-Full": "Iso",
        "Mono-Lattice": "Mono",
        "LMF-Summary": "Sum",
        "LMF-CLP-NoGate": "NoGate",
        "Isolated-CLP": "IsoClp",
        "LMF-CLP": "Clp",
    }
    stress_arms = {
        "Isolated-Full": "Iso",
        "LMF-CLP-NoGate": "NoGate",
        "Isolated-CLP": "IsoClp",
        "LMF-CLP": "Clp",
    }

    for run in conf["runs"]:
        mtag = model_tags[run["model_id"]]
        for arm_name, atag in conf_arms.items():
            rec = run["arms"][arm_name]
            p = f"\\newcommand{{\\cf{mtag}{atag}"
            lines.append(f"{p}AnsAcc}}{{{rec['answerable_acc_pct']:.1f}}}")
            lines.append(f"{p}SingleAcc}}{{{rec['single_lookup_acc_pct']:.1f}}}")
            lines.append(f"{p}DiffAcc}}{{{rec['cross_doc_diff_acc_pct']:.1f}}}")
            lines.append(f"{p}BoolAcc}}{{{rec['cross_doc_bool_acc_pct']:.1f}}}")
            lines.append(f"{p}EditAcc}}{{{rec['post_edit_acc_pct']:.1f}}}")
            lines.append(f"{p}Stale}}{{{rec['stale_error_pct']:.1f}}}")
            lines.append(f"{p}NearAbst}}{{{rec['near_miss_abstention_pct']:.1f}}}")
            lines.append(f"{p}CovAllow}}{{{rec['overall_coverage_allowed_pct']:.1f}}}")
            lines.append(f"{p}AbstAllow}}{{{rec['overall_abstention_allowed_pct']:.1f}}}")
            lines.append(f"{p}AnsAbstAllow}}{{{rec['answerable_abstention_allowed_pct']:.1f}}}")
            lines.append(f"{p}ErrAllow}}{{{rec['unlabelled_errors_allowed']}}}")
            lines.append(f"{p}ErrForced}}{{{rec['unlabelled_errors_forced']}}}")
            lines.append(f"{p}LabGuessF}}{{{rec['labelled_guesses_forced']}}}")
            lines.append(f"{p}TokK}}{{{rec['total_llm_tokens'] / 1000.0:.1f}}}")
            lines.append(f"{p}TokRaw}}{{{rec['total_llm_tokens']:,}}}")
            lines.append(f"{p}IngestK}}{{{rec['component_ingest_tokens'] / 1000.0:.1f}}}")
            lines.append(f"{p}IngestRaw}}{{{rec['component_ingest_tokens']:,}}}")
            lines.append(f"{p}TokRatio}}{{{rec['token_ratio_vs_isolated']:.2f}}}")
            lines.append(f"{p}WallS}}{{{rec['wall_seconds']:.1f}}}")
            lines.append(f"{p}WallRatio}}{{{rec['wall_ratio_vs_isolated']:.2f}}}")

        pt = {c["contrast"]: c for c in run["paired_tests_holm_family_m5"]}
        c_sum = pt["LMF-CLP vs LMF-Summary (answerable_acc)"]
        c_iso = pt["LMF-CLP vs Isolated-Full (answerable_acc)"]
        f_iso = pt["LMF-CLP vs Isolated-Full (forced_rows unlabelled_free)"]
        f_ng = pt["LMF-CLP vs LMF-CLP-NoGate (forced_rows unlabelled_free)"]
        lines.append(f"\\newcommand{{\\cf{mtag}DiffVsIso}}{{{c_iso['diff_pp']:+.1f}}}")
        lines.append(f"\\newcommand{{\\cf{mtag}PHolmAccIso}}{{{_fmt_p(c_iso['p_holm'])}}}")
        lines.append(f"\\newcommand{{\\cf{mtag}PHolmAccSum}}{{{_fmt_p(c_sum['p_holm'])}}}")
        lines.append(f"\\newcommand{{\\cf{mtag}PHolmFabIso}}{{{_fmt_p(f_iso['p_holm'])}}}")
        lines.append(f"\\newcommand{{\\cf{mtag}PHolmFabNoGate}}{{{_fmt_p(f_ng['p_holm'])}}}")

        sh = run["lmf_vs_isolated_clp_check"]
        lines.append(f"\\newcommand{{\\cf{mtag}StressIngestRatioX}}{{{sh['stress_ingest_reduction_x']:.1f}}}")

        # 3. Stress-60 macros (\st...)
        for arm_name, atag in stress_arms.items():
            rec = run["stress_suite_60"][arm_name]
            p = f"\\newcommand{{\\st{mtag}{atag}"
            lines.append(f"{p}AnsAcc}}{{{rec['answerable_acc_pct']:.1f}}}")
            lines.append(f"{p}ProseAcc}}{{{rec['prose_untagged_acc_pct']:.1f}}}")
            lines.append(f"{p}NoBtAcc}}{{{rec['natural_no_backticks_acc_pct']:.1f}}}")
            lines.append(f"{p}ThreeOpAcc}}{{{rec['three_operand_arith_acc_pct']:.1f}}}")
            lines.append(f"{p}FarAbst}}{{{rec['near_miss_abstention_pct']:.1f}}}")
            lines.append(f"{p}CovAllow}}{{{rec['overall_coverage_allowed_pct']:.1f}}}")
            lines.append(f"{p}ErrAllow}}{{{rec['unlabelled_errors_allowed']}}}")
            lines.append(f"{p}ErrForced}}{{{rec['unlabelled_errors_forced']}}}")
            lines.append(f"{p}LabGuessF}}{{{rec['labelled_guesses_forced']}}}")
            lines.append(f"{p}IngestK}}{{{rec['component_ingest_tokens'] / 1000.0:.1f}}}")
            lines.append(f"{p}TokK}}{{{rec['total_llm_tokens'] / 1000.0:.1f}}}")
            lines.append(f"{p}TokRatio}}{{{rec['token_ratio_vs_isolated']:.2f}}}")
            lines.append(f"{p}WallRatio}}{{{rec['wall_ratio_vs_isolated']:.2f}}}")

    # 4. Experiment 1 timing & 10k churn macros
    sec = exp1["security_and_scaling_microbenchmarks"]
    rt = sec["refusal_timing_3000_probes"]
    ch = sec["org_10k_churn_250_mutations"]
    lines.append(f"\\newcommand{{\\rtHotMeanUs}}{{{rt['existing_hot_cached_doc']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtColdMeanUs}}{{{rt['existing_cold_doc']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtMissMeanUs}}{{{rt['missing_doc']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdP}}{{{rt['hot_vs_cold']['p_value']:.2f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdT}}{{{rt['hot_vs_cold']['welch_t']:.2f}}}")
    lines.append(f"\\newcommand{{\\rtMissColdDiffNs}}{{{rt['missing_vs_cold']['diff_mean_us'] * 1000.0:.0f}}}")
    lines.append(f"\\newcommand{{\\chGlobalRenewPct}}{{{ch['global_epoch_baseline']['o1_renewal_rate_pct']:.1f}}}")
    lines.append(f"\\newcommand{{\\chScopedRenewPct}}{{{ch['scoped_pair_epoch']['o1_renewal_rate_pct']:.1f}}}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported {len(lines) - 1} verified macros to {out_path}")


if __name__ == "__main__":
    main()
