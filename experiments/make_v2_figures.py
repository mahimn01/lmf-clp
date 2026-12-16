"""Generate publication-grade vector PDF figures (TrueType fonts only, zero Type-3) for LMF-CLP."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    exp1_path = root / "experiments" / "results" / "exp1_codeowners_results.json"
    exp2_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else (root / "experiments" / "results" / "exp2_v2_overhaul_results.json")
    )
    out_dir = Path(sys.argv[2]) if len(sys.argv[2:]) >= 1 else (root / "paper" / "figures")
    fu_path = root / "experiments" / "results" / "exp2_v2_followup_results.json"
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.4,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
        }
    )

    exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    primary_repos = {r["repo"]: r for r in exp1["repositories"] if r.get("is_primary")}
    pat_union = {r["repo"]: r for r in exp1["repositories"] if r["mode"] == "github_codeowners_pattern_union"}
    leaf_sens = {r["repo"]: r for r in exp1["repositories"] if r["mode"] == "prow_owners_leaf_only"}

    # Figure 1: (a) Full-tau native tuple-intersection CDF, (b) Scale-free R_min & empty meets
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.95))

    taus = [0, 1, 2, 3, 4, 5, 8, 10, 15, 20, 30]
    cdf_specs = [
        ("vllm-project/vllm", "vLLM (CODEOWNERS)", "#b2182b", "-", "o"),
        ("envoyproxy/envoy", "Envoy (CODEOWNERS)", "#e66101", "-", "s"),
        ("apache/airflow", "Airflow (CODEOWNERS)", "#c58b00", "-", "^"),
        ("kubernetes/kubernetes", "K8s (Prow OWNERS)", "#1f78b4", "--", "D"),
        ("kubernetes-sigs/cluster-api", "Cluster-API (Prow)", "#2b8cbe", "-.", "v"),
        ("knative/serving", "Knative (Prow 1-team)", "#2ca25f", ":", "P"),
    ]
    for r_key, lbl, col, ls, mk in cdf_specs:
        ys = [primary_repos[r_key]["cdf_mono_weighted_pct"][str(t)] for t in taus]
        ax1.plot(taus, ys, marker=mk, markersize=3.5, linewidth=1.35, linestyle=ls, color=col, label=lbl)

    ax1.axvline(3.0, color="#888888", linestyle=":", linewidth=0.9)
    ax1.axvline(5.0, color="#1f78b4", linestyle=":", linewidth=0.9, alpha=0.65)
    ax1.set_xlabel(r"Tuple-intersection audience $\tau$")
    ax1.set_ylabel(r"Arity-weighted work $\leq \tau$ (%)")
    ax1.set_title(r"(a) Native tuple-audience CDF ($\tau \in [0, 30]$)")
    ax1.set_xlim(-0.8, 30.8)
    ax1.set_ylim(-2, 106)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, fontsize=6.8)

    repo_order = [
        ("vllm-project/vllm", "vLLM"),
        ("envoyproxy/envoy", "Envoy"),
        ("apache/airflow", "Airflow"),
        ("kubernetes/kubernetes", "K8s"),
        ("kubernetes-sigs/cluster-api", "Cluster\nAPI"),
        ("knative/serving", "Knative"),
    ]
    x = np.arange(len(repo_order))
    w = 0.34
    rmin_nat = [primary_repos[r]["rmin_retention_weighted_pct"] for r, _ in repo_order]
    empty_w = [primary_repos[r]["empty_meet_weighted_pct"] for r, _ in repo_order]

    ax2.bar(x - w / 2, rmin_nat, width=w, color="#1f78b4", alpha=0.88, label=r"Native retention $R_{\min}$")
    ax2.bar(x + w / 2, empty_w, width=w, color="#d62728", alpha=0.88, label=r"Native empty meet ($\tau{=}0$)")

    co_repos = ["vllm-project/vllm", "envoyproxy/envoy", "apache/airflow"]
    prow_repos = ["kubernetes/kubernetes", "kubernetes-sigs/cluster-api", "knative/serving"]
    ax2.scatter(
        [0 - w / 2, 1 - w / 2, 2 - w / 2],
        [pat_union[r]["rmin_retention_weighted_pct"] for r in co_repos],
        marker="s", s=30, facecolors="none", edgecolors="#542788", linewidths=1.4, zorder=6,
        label=r"CODEOWNERS pattern-union ($R_{\min}$)",
    )
    ax2.scatter(
        [3 - w / 2, 4 - w / 2, 5 - w / 2],
        [leaf_sens[r]["rmin_retention_weighted_pct"] for r in prow_repos],
        marker="D", s=30, facecolors="none", edgecolors="#7f0000", linewidths=1.4, zorder=6,
        label=r"Prow leaf-only ($R_{\min}$)",
    )
    ax2.axhline(100.0, color="#2ca02c", linestyle="--", linewidth=1.0, alpha=0.85, label=r"LMF per-file ($\rho{=}0$: 100%)")
    ax2.axvline(2.5, color="#777777", linestyle=":", linewidth=0.9)
    ax2.text(1.0, 109.5, "CODEOWNERS", ha="center", va="top", fontsize=7.2, color="#333333")
    ax2.text(4.0, 109.5, "Prow OWNERS", ha="center", va="top", fontsize=7.2, color="#333333")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in repo_order], fontsize=7.4)
    ax2.set_ylabel("Arity-weighted share (%)")
    ax2.set_title(r"(b) Retention $R_{\min}$ & empty meets")
    ax2.set_ylim(-2, 114)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.grid(True, axis="y", alpha=0.25)

    fig1.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.29, wspace=0.24)
    h2, l2 = ax2.get_legend_handles_labels()
    fig1.legend(h2, l2, loc="lower center", bbox_to_anchor=(0.52, 0.01), ncol=3, frameon=True, fontsize=6.7, columnspacing=0.9)

    fig1.savefig(out_dir / "fig1_acl_sharing_v2.pdf")
    plt.close(fig1)

    # Figure 2: Clean 2x2 Pareto showing BOTH Qwen3.5-4B (top) and Qwen3.5-9B (bottom),
    #           with zero colliding labels and readable >=7.5pt typography!
    if exp2_path.exists():
        exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
        fu = json.loads(fu_path.read_text(encoding="utf-8")) if fu_path.exists() else None
        fu_by_m = {r["model_id"]: r for r in fu["runs"]} if fu else {}

        fig2, axes = plt.subplots(2, 2, figsize=(6.3, 4.35), sharey=True)

        styles = {
            "No-Context": ("#777777", "x", 5.8),
            "Isolated-Full": ("#111111", "o", 5.5),
            "Isolated-Full+Gate": ("#17becf", "P", 6.0),
            "Mono-Lattice": ("#ff7f0e", "D", 5.6),
            "Mono-Lattice-Matched": ("#b35806", "d", 6.5),
            "LMF-Summary": ("#d62728", "v", 5.6),
            "LMF-Summary-Matched": ("#e7298a", "^", 6.2),
            "LMF-BM25-NoOverlap": ("#1b9e77", "<", 6.0),
            "LMF-CLP-NoSup": ("#8c564b", ">", 6.0),
            "LMF-CLP-NoGate": ("#7570b3", "s", 5.8),
            "LMF-CLP": ("#1f77b4", "*", 8.2),
        }

        for r_idx, run in enumerate(exp2["runs"][:2]):
            mid = run["model_id"]
            m_short = "Qwen3.5-4B" if "4B" in mid else "Qwen3.5-9B"
            f_run = fu_by_m.get(mid)

            for c_idx, (suite_key, s_label) in enumerate(
                (("suite_a_v2", "Suite A v2 (n=120 ans.)"), ("suite_b_multihop_v2", "MultiHop-RAG v2 (n=120 ans.)"))
            ):
                ax = axes[r_idx, c_idx]
                arms = run[suite_key]["arms"]
                base_tot = arms["Isolated-Full"]["total_tokens"]

                # Plot main arms
                for arm_name, (col, mk, ms) in styles.items():
                    if arm_name in arms:
                        rec = arms[arm_name]
                        x_val = rec["token_ratio"]
                        y_val = rec["answerable_acc_pct"]
                        lo, hi = rec["answerable_ci95"]
                    elif f_run:
                        f_dict = f_run.get("suite_a_followup_512" if suite_key == "suite_a_v2" else "multihop_followup", {})
                        if arm_name not in f_dict:
                            continue
                        rec = f_dict[arm_name]
                        x_val = rec["total_tokens"] / max(1, base_tot)
                        y_val = rec["answerable_acc_pct"]
                        lo, hi = rec["answerable_ci95"]
                    else:
                        continue
                    ax.errorbar(
                        x_val,
                        y_val,
                        yerr=[[max(0.0, y_val - lo)], [max(0.0, hi - y_val)]],
                        fmt=mk,
                        color=col,
                        markersize=ms,
                        capsize=2.2,
                        elinewidth=0.95,
                        label=arm_name,
                        zorder=5 if "Matched" in arm_name or arm_name in ("LMF-CLP-NoSup", "LMF-CLP") else 4,
                    )

                if c_idx == 1 and "multihop_rag_meta" in run:
                    ay = run["multihop_rag_meta"]["always_yes_acc_pct"]
                    ax.axhline(ay, color="#777777", linestyle="--", linewidth=0.9)
                    ax.text(1.66, ay - 3.0, f"Always-Yes ({ay:.1f}%)", ha="right", va="top", fontsize=6.8, color="#555555")

                panel_letter = "abcd"[r_idx * 2 + c_idx]
                ax.set_title(f"({panel_letter}) {m_short} — {s_label}", fontsize=8.4)
                ax.grid(True, alpha=0.25)
                ax.set_ylim(-2, 106)
                if c_idx == 0:
                    ax.set_ylabel("Answerable acc. (%)")
                    ax.set_xlim(0.0, 2.35 if f_run else 1.98)
                else:
                    ax.set_xlim(-0.05, 1.72)
                if r_idx == 1:
                    ax.set_xlabel("Relative total LLM tokens (ingest + query)")

        # Collect deduplicated legend handles across all panels
        seen_lbls: set[str] = set()
        h_all, l_all = [], []
        for ax in axes.flat:
            for h, l in zip(*ax.get_legend_handles_labels()):
                if l not in seen_lbls:
                    seen_lbls.add(l)
                    h_all.append(h)
                    l_all.append(l)

        fig2.subplots_adjust(left=0.085, right=0.985, top=0.93, bottom=0.22, wspace=0.10, hspace=0.34)
        fig2.legend(
            h_all,
            l_all,
            loc="lower center",
            bbox_to_anchor=(0.53, 0.01),
            ncol=4,
            frameon=True,
            fontsize=6.9,
            columnspacing=0.9,
            handletextpad=0.35,
        )

        fig2.savefig(out_dir / "fig2_v2_pareto.pdf")
        plt.close(fig2)

    print(f"Generated TrueType-only v2 figures in {out_dir}")


if __name__ == "__main__":
    main()
