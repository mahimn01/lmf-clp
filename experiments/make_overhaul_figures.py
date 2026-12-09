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

    # Figure 1: (a) Empirical Audience-Size CDF on envoyproxy/envoy (CODEOWNERS),
    #           (b) 720 Merged PRs Across 6 Public Repos Under Native Ownership Semantics (+ Leaf-Only Sensitivity)
    exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    primary_repos = {r["repo"]: r for r in exp1["repositories"] if r.get("is_primary")}
    leaf_sens = {r["repo"]: r for r in exp1["repositories"] if r["mode"] == "prow_owners_leaf_only"}

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.22), constrained_layout=True)

    env = primary_repos["envoyproxy/envoy"]
    taus = [0, 1, 2, 3, 5, 10, 15, 20, 30]
    cdf_mono = [env["cdf_mono_weighted_pct"][str(t)] for t in taus]
    cdf_cover = [env["cdf_cover_weighted_pct"][str(t)] for t in taus]
    cdf_doc = [env["cdf_doc_weighted_pct"][str(t)] for t in taus]
    cdf_lmf = [(d + 0.15 * m) / 1.15 for d, m in zip(cdf_doc, cdf_mono)]

    ax1.plot(taus, cdf_cover, marker="s", markersize=3.3, linewidth=1.1, color="#8c564b", label="Named-team cover")
    ax1.plot(taus, cdf_mono, marker="o", markersize=3.5, linewidth=1.3, color="#d62728", label="Tuple intersection (Mono)")
    ax1.plot(
        taus,
        cdf_doc,
        marker=".",
        markersize=3.8,
        linewidth=1.2,
        linestyle="-",
        color="#2ca02c",
        label=r"LMF $M_1$ ($\rho=0$)",
    )
    ax1.plot(
        taus,
        cdf_lmf,
        marker="^",
        markersize=3.5,
        linewidth=1.1,
        linestyle="--",
        color="#1f77b4",
        label=r"LMF $M_2$ ($\rho=0.15$)",
    )
    ax1.axvline(3.0, color="#666666", linestyle="--", linewidth=0.8)
    ax1.set_xlabel(r"Authorized audience size threshold $\tau$")
    ax1.set_ylabel(r"Arity-weighted work $\leq \tau$ (%)")
    ax1.set_title("(a) Audience CDF: envoyproxy/envoy")
    ax1.set_xlim(-0.5, 30.5)
    ax1.set_ylim(0, 103)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, fontsize=6.2)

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

    ax2.bar(x - w, mono_bars, width=w, color="#d62728", alpha=0.88, label="Tuple intersection (native)")
    ax2.bar(x, m1_bars, width=w, color="#2ca02c", alpha=0.88, label=r"LMF $M_1$ ($\rho=0$)")
    ax2.bar(x + w, m2_bars, width=w, color="#1f77b4", alpha=0.88, label=r"LMF $M_2$ ($\rho=0.15$)")

    # Overlay hollow diamonds for Prow leaf-only (no-inheritance) sensitivity on K8s, Cluster-API, Knative
    sens_x = [3 - w, 4 - w, 5 - w]
    sens_y = [
        leaf_sens["kubernetes/kubernetes"]["mono_narrow_weighted_pct"],
        leaf_sens["kubernetes-sigs/cluster-api"]["mono_narrow_weighted_pct"],
        leaf_sens["knative/serving"]["mono_narrow_weighted_pct"],
    ]
    ax2.scatter(
        sens_x,
        sens_y,
        marker="D",
        s=26,
        facecolors="none",
        edgecolors="#7f0000",
        linewidths=1.25,
        zorder=6,
        label="Leaf-only OWNERS sens.",
    )
    ax2.axvline(2.5, color="#777777", linestyle=":", linewidth=0.95)
    ax2.text(1.0, 106.5, "GitHub CODEOWNERS", ha="center", va="top", fontsize=6.2, color="#333333")
    ax2.text(4.0, 106.5, "Prow OWNERS", ha="center", va="top", fontsize=6.2, color="#333333")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in repo_order], fontsize=6.5)
    ax2.set_ylabel(r"Narrow work ($\leq 3$ users, %)")
    ax2.set_title("(b) 720 merged PRs across 6 public repos")
    ax2.set_ylim(0, 110)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="center right", bbox_to_anchor=(0.995, 0.34), frameon=True, fontsize=5.6)

    fig1.savefig(out_dir / "fig1_acl_sharing.pdf")
    plt.close(fig1)

    # Figure 2: 2-Panel Matched-Budget QA Pareto (5-Seed Suite A & 80-Query External MultiHop-RAG on 9B)
    if exp2_path.exists():
        exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
        runs = exp2["runs"]
        run_9b = runs[-1]
        sa_key = "suite_a_5seed" if "suite_a_5seed" in run_9b else "suite_a_3seed"
        fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(6.5, 2.18), constrained_layout=True)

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
                panel_ax.set_ylabel("Answerable accuracy (%, 95% CI)")
                panel_ax.legend(loc="lower right", frameon=True, fontsize=6.0, ncol=2)
            panel_ax.set_title(title_str)
            panel_ax.grid(True, alpha=0.25)
            panel_ax.set_ylim(0, 105)

        fig2.savefig(out_dir / "fig2_stageb_pareto.pdf")
        plt.close(fig2)

    print(f"Generated figures in {out_dir}")


if __name__ == "__main__":
    main()
