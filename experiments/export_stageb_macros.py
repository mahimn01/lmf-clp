"""Export verified Stage B JSON metrics to LaTeX macros (zero manual transcription)."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _fmt_p(p: float) -> str:
    if p == 0.0 or p < 1e-12:
        return "< 10^{-12}"
    if p < 1e-3:
        exp = int(f"{p:.1e}".split("e")[1])
        mant = float(f"{p:.1e}".split("e")[0])
        return f"= {mant:.1f} \\times 10^{{{exp}}}"
    return f"= {p:.3f}"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (root / "experiments" / "results" / "exp2_stageb_amended.json")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else (root / "paper" / "stageb_metrics.tex")

    data = json.loads(in_path.read_text(encoding="utf-8"))
    lines = ["% Auto-generated from " + in_path.name + " -- DO NOT EDIT BY HAND"]

    arm_tags = {
        "Isolated-Full": "Iso",
        "Mono-Lattice": "Mono",
        "LMF-Summary": "Sum",
        "LMF-CLP-NoGate": "NoGate",
        "LMF-CLP": "Clp",
    }
    model_tags = {
        "mlx-community/Qwen3.5-4B-4bit": "FourB",
        "mlx-community/Qwen3.5-9B-4bit": "NineB",
    }

    for run in data["runs"]:
        mtag = model_tags[run["model_id"]]
        for arm_name, atag in arm_tags.items():
            rec = run["arms"][arm_name]
            prefix = f"\\newcommand{{\\sb{mtag}{atag}"
            lines.append(f"{prefix}AnsAcc}}{{{rec['answerable_acc_pct']:.1f}}}")
            lines.append(f"{prefix}SingleAcc}}{{{rec['single_lookup_acc_pct']:.1f}}}")
            lines.append(f"{prefix}DiffAcc}}{{{rec['cross_doc_diff_acc_pct']:.1f}}}")
            lines.append(f"{prefix}BoolAcc}}{{{rec['cross_doc_bool_acc_pct']:.1f}}}")
            lines.append(f"{prefix}EditAcc}}{{{rec['post_edit_acc_pct']:.1f}}}")
            lines.append(f"{prefix}Stale}}{{{rec['stale_error_pct']:.1f}}}")
            lines.append(f"{prefix}NearAbst}}{{{rec['near_miss_abstention_pct']:.1f}}}")
            lines.append(f"{prefix}ErrAllow}}{{{rec['unlabelled_errors_allowed']}}}")
            lines.append(f"{prefix}ErrForced}}{{{rec['unlabelled_errors_forced']}}}")
            lines.append(f"{prefix}FabForced}}{{{rec['near_miss_fabrications_forced']}}}")
            lines.append(f"{prefix}TokK}}{{{rec['total_llm_tokens'] / 1000.0:.1f}}}")
            lines.append(f"{prefix}TokRaw}}{{{rec['total_llm_tokens']:,}}}")
            lines.append(f"{prefix}IngestTok}}{{{rec['component_ingest_tokens']:,}}}")
            lines.append(f"{prefix}TokRatio}}{{{rec['token_ratio_vs_isolated']:.2f}}}")
            lines.append(f"{prefix}WallS}}{{{rec['wall_seconds']:.1f}}}")
            lines.append(f"{prefix}Leaks}}{{{rec['leak_count']}}}")
            lines.append(f"{prefix}RefLookups}}{{{rec['refused_cache_lookups']}}}")
            if rec.get("calibration_oof"):
                lines.append(f"{prefix}Ece}}{{{rec['calibration_oof']['ece']:.4f}}}")
                lines.append(f"{prefix}Aurc}}{{{rec['calibration_oof']['aurc']:.4f}}}")

        # Paired tests
        pt = {c["contrast"]: c for c in run["paired_tests"]}
        c_sum = pt["LMF-CLP vs LMF-Summary (answerable_acc)"]
        c_iso = pt["LMF-CLP vs Isolated-Full (answerable_acc)"]
        f_iso = pt["LMF-CLP vs Isolated-Full (forced_rows unlabelled_free)"]
        f_sum = pt["LMF-CLP vs LMF-Summary (forced_rows unlabelled_free)"]
        f_ng = pt["LMF-CLP vs LMF-CLP-NoGate (forced_rows unlabelled_free)"]

        lines.append(f"\\newcommand{{\\sb{mtag}DiffVsSum}}{{{c_sum['diff_pp']:+.1f}}}")
        lines.append(f"\\newcommand{{\\sb{mtag}PVsSum}}{{{_fmt_p(c_sum['p_raw'])}}}")
        lines.append(f"\\newcommand{{\\sb{mtag}DiffVsIso}}{{{c_iso['diff_pp']:+.1f}}}")
        lines.append(f"\\newcommand{{\\sb{mtag}PVsIso}}{{{_fmt_p(c_iso['p_raw'])}}}")
        lines.append(f"\\newcommand{{\\sb{mtag}PFabIso}}{{{_fmt_p(f_iso['p_raw'])}}}")
        lines.append(f"\\newcommand{{\\sb{mtag}PFabSum}}{{{_fmt_p(f_sum['p_raw'])}}}")
        lines.append(f"\\newcommand{{\\sb{mtag}PFabNoGate}}{{{_fmt_p(f_ng['p_raw'])}}}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported {len(lines)-1} macros to {out_path}")


if __name__ == "__main__":
    main()
