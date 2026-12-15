"""Generate vector PDF figures for the refocused 6-page LMF-CLP workshop paper."""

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
        else (root / "experiments" / "results" / "exp2_overhaul_results.json")
    )
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else (root / "paper" / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.2,
            "axes.titlesize": 8.8,
            "axes.labelsize": 8.2,
            "legend.fontsize": 6.8,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
        }
    )

    # Figure 1: (a) 6-Repository Tuple-Intersection Audience CDFs Under Native Ownership Rules,
    #           (b) 720 Merged PRs Across 6 Public Repos With Symmetric Inheritance Counterfactuals
    exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    primary_repos = {r["repo"]: r for r in exp1["repositories"] if r.get("is_primary")}
    pat_union = {r["repo"]: r for r in exp1["repositories"] if r["mode"] == "github_codeowners_pattern_union"}
    root_inh = {r["repo"]: r for r in exp1["repositories"] if r["mode"] == "github_codeowners_root_inherited"}
    leaf_sens = {r["repo"]: r for r in exp1["repositories"] if r["mode"] == "prow_owners_leaf_only"}

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.26), constrained_layout=True)

    taus = [0, 1, 2, 3, 5, 10, 15, 20, 30]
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
        ax1.plot(taus, ys, marker=mk, markersize=3.2, linewidth=1.2, linestyle=ls, color=col, label=lbl)

    ax1.axvline(3.0, color="#666666", linestyle="--", linewidth=0.8)
    ax1.set_xlabel(r"Tuple-intersection audience threshold $\tau$")
    ax1.set_ylabel(r"Arity-weighted work $\leq \tau$ (%)")
    ax1.set_title("(a) Native tuple-audience CDF (all 6 repos)")
    ax1.set_xlim(-0.5, 30.5)
    ax1.set_ylim(0, 104)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, fontsize=5.5)

    repo_order = [
        ("vllm-project/vllm", "vLLM"),
        ("envoyproxy/envoy", "Envoy"),
        ("apache/airflow", "Airflow"),
        ("kubernetes/kubernetes", "K8s"),
        ("kubernetes-sigs/cluster-api", "Cluster-\nAPI"),
        ("knative/serving", "Knative\n(1-team)"),
    ]
    x = np.arange(len(repo_order))
    w = 0.25
    mono_bars = [primary_repos[r]["mono_narrow_weighted_pct"] for r, _ in repo_order]
    m1_bars = [primary_repos[r]["doc_floor_m1_weighted_pct"] for r, _ in repo_order]
    m2_bars = [primary_repos[r]["lmf_m2_weighted_pct_by_rho"]["0.15"] for r, _ in repo_order]

    ax2.bar(x - w, mono_bars, width=w, color="#d62728", alpha=0.88, label="Tuple meet (native)")
    ax2.bar(x, m1_bars, width=w, color="#2ca02c", alpha=0.88, label=r"LMF $M_1$ ($\rho=0$)")
    ax2.bar(x + w, m2_bars, width=w, color="#1f77b4", alpha=0.88, label=r"LMF $M_2$ ($\rho=0.15$)")

    # Symmetric counterfactuals on GitHub CODEOWNERS (x=0,1,2) and Prow OWNERS (x=3,4,5)
    co_repos = ["vllm-project/vllm", "envoyproxy/envoy", "apache/airflow"]
    co_x = [0 - w, 1 - w, 2 - w]
    ax2.scatter(
        co_x,
        [pat_union[r]["mono_narrow_weighted_pct"] for r in co_repos],
        marker="s",
        s=24,
        facecolors="none",
        edgecolors="#542788",
        linewidths=1.2,
        zorder=6,
        label="CODEOWNERS pattern-union",
    )
    ax2.scatter(
        co_x,
        [root_inh[r]["mono_narrow_weighted_pct"] for r in co_repos],
        marker="v",
        s=26,
        color="#542788",
        zorder=6,
        label="CODEOWNERS + root inherit",
    )

    prow_repos = ["kubernetes/kubernetes", "kubernetes-sigs/cluster-api", "knative/serving"]
    sens_x = [3 - w, 4 - w, 5 - w]
    ax2.scatter(
        sens_x,
        [leaf_sens[r]["mono_narrow_weighted_pct"] for r in prow_repos],
        marker="D",
        s=25,
        facecolors="none",
        edgecolors="#7f0000",
        linewidths=1.25,
        zorder=6,
        label="Prow leaf-only (no inherit)",
    )
    ax2.axvline(2.5, color="#777777", linestyle=":", linewidth=0.95)
    ax2.text(1.0, 107.0, "GitHub CODEOWNERS", ha="center", va="top", fontsize=6.1, color="#333333")
    ax2.text(4.0, 107.0, "Prow OWNERS", ha="center", va="top", fontsize=6.1, color="#333333")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in repo_order], fontsize=6.4)
    ax2.set_ylabel(r"Narrow work ($\leq 3$ users, %)")
    ax2.set_title("(b) Symmetric inheritance & LMF (720 PRs)")
    ax2.set_ylim(-4, 111)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="center right", bbox_to_anchor=(0.998, 0.345), frameon=True, fontsize=4.85, labelspacing=0.28)

    fig1.savefig(out_dir / "fig1_acl_sharing.pdf")
    plt.close(fig1)

    # Figure 2: 2-Panel Matched-Budget QA Pareto (5-Seed Suite A & 80-Query External MultiHop-RAG on 9B)
    if exp2_path.exists():
        exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
        runs = exp2["runs"]
        run_9b = runs[-1]
        sa_key = "suite_a_5seed" if "suite_a_5seed" in run_9b else "suite_a_3seed"
        fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(6.5, 1.98), constrained_layout=True)

        colors = {
            "Isolated-Full": "#5f6368",
            "Isolated-Full+Gate": "#17becf",
            "Mono-Lattice": "#ff7f0e",
            "LMF-Summary": "#d62728",
            "LMF-BM25": "#2ca02c",
            "LMF-CLP-NoGate": "#9467bd",
            "LMF-CLP": "#1f77b4",
        }
        markers = {
            "Isolated-Full": "o",
            "Isolated-Full+Gate": "P",
            "Mono-Lattice": "D",
            "LMF-Summary": "v",
            "LMF-BM25": "^",
            "LMF-CLP-NoGate": "s",
            "LMF-CLP": "*",
        }

        for panel_ax, suite_key, title_str in (
            (bx1, sa_key, "(a) 5-Seed Code/Postmortem QA (9B, n=120 ans.)"),
            (bx2, "suite_b_multihop_rag", "(b) External MultiHop-RAG (9B, n=60 ans.)"),
        ):
            arms = run_9b[suite_key]["arms"]
            for arm_name, rec in arms.items():
                if arm_name not in colors:
                    continue
                ms = 8.0 if arm_name == "LMF-CLP" else 5.5
                y = rec["answerable_acc_pct"]
                lo, hi = rec["answerable_ci95"]
                panel_ax.errorbar(
                    rec["token_ratio"],
                    y,
                    yerr=[[max(0.0, y - lo)], [max(0.0, hi - y)]],
                    fmt=markers[arm_name],
                    color=colors[arm_name],
                    markersize=ms,
                    capsize=2.3,
                    elinewidth=0.95,
                    label=arm_name,
                    zorder=5 if arm_name in ("LMF-CLP-NoGate", "LMF-BM25") else 4,
                )
            panel_ax.set_xlabel("Relative total LLM tokens (ingest + query)")
            if panel_ax is bx1:
                panel_ax.set_ylabel("Answerable accuracy (%)")
                panel_ax.legend(loc="lower right", frameon=True, fontsize=6.0, ncol=2)
            panel_ax.set_title(title_str)
            panel_ax.grid(True, alpha=0.25)
            panel_ax.set_ylim(0, 105)

        fig2.savefig(out_dir / "fig2_stageb_pareto.pdf")
        plt.close(fig2)

    print(f"Generated figures in {out_dir}")


if __name__ == "__main__":
    main()
