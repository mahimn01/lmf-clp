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

    # Figure 1: (a) Empirical Audience-Size CDF on kubernetes/kubernetes, (b) 4 Real CODEOWNERS/OWNERS Repos
    exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    leaf_repos = {r["repo"]: r for r in exp1["repositories"] if r["mode"] == "leaf_subsystem"}

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.35), constrained_layout=True)

    k8s = leaf_repos["kubernetes/kubernetes"]
    taus = [0, 1, 2, 3, 5, 10, 15, 20, 30]
    cdf_mono = [k8s["cdf_mono_weighted_pct"][str(t)] for t in taus]
    cdf_cover = [k8s["cdf_cover_weighted_pct"][str(t)] for t in taus]
    cdf_doc = [k8s["cdf_doc_weighted_pct"][str(t)] for t in taus]
    cdf_lmf = [(d + 0.15 * m) / 1.15 for d, m in zip(cdf_doc, cdf_mono)]

    ax1.plot(taus, cdf_cover, marker="s", markersize=3.5, linewidth=1.1, color="#8c564b", label="Named-team cover")
    ax1.plot(taus, cdf_mono, marker="o", markersize=3.6, linewidth=1.3, color="#d62728", label="Tuple intersection (Mono)")
    ax1.plot(taus, cdf_lmf, marker="^", markersize=3.8, linewidth=1.4, color="#1f77b4", label=r"LMF $M_2$ ($\rho=0.15$)")
    ax1.plot(
        taus, cdf_doc, marker=".", markersize=3.8, linewidth=1.1, linestyle=":", color="#2ca02c", label=r"Single-file floor $M_1$"
    )
    ax1.axvline(3.0, color="#666666", linestyle="--", linewidth=0.8)
    ax1.set_xlabel(r"Authorized audience size threshold $\tau$")
    ax1.set_ylabel(r"Arity-weighted work $\leq \tau$ (%)")
    ax1.set_title("(a) Audience CDF: kubernetes/kubernetes")
    ax1.set_xlim(-0.5, 30.5)
    ax1.set_ylim(0, 103)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", frameon=True)

    repo_order = [
        ("envoyproxy/envoy", "Envoy\n(CODEOWNERS)"),
        ("kubernetes/kubernetes", "Kubernetes\n(OWNERS)"),
        ("kubernetes-sigs/cluster-api", "Cluster-API\n(OWNERS)"),
        ("knative/serving", "Knative\n(1-team ctrl)"),
    ]
    x = np.arange(len(repo_order))
    w = 0.25
    mono_bars = [leaf_repos[r]["mono_narrow_weighted_pct"] for r, _ in repo_order]
    m2_bars = [leaf_repos[r]["lmf_m2_weighted_pct_by_rho"]["0.15"] for r, _ in repo_order]
    m1_bars = [leaf_repos[r]["doc_floor_m1_weighted_pct"] for r, _ in repo_order]

    ax2.bar(x - w, mono_bars, width=w, color="#d62728", alpha=0.88, label="Tuple intersection")
    ax2.bar(x, m2_bars, width=w, color="#1f77b4", alpha=0.90, label=r"LMF $M_2$ ($\rho=0.15$)")
    ax2.bar(x + w, m1_bars, width=w, color="#2ca02c", alpha=0.85, label=r"Single-file floor $M_1$")
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in repo_order], fontsize=6.3)
    ax2.set_ylabel(r"Narrow-audience work ($\leq 3$ users, %)")
    ax2.set_title("(b) 480 merged PRs across 4 public repos")
    ax2.set_ylim(0, 96)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right", frameon=True)

    fig1.savefig(out_dir / "fig1_acl_sharing.pdf")
    plt.close(fig1)

    # Figure 2: 7-Arm QA Results (Suite A 3-seed 9B, External MultiHop-RAG 9B, Forced Unmarked Errors 4B & 9B)
    if exp2_path.exists():
        exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
        runs = exp2["runs"]
        run_9b = runs[-1]
        fig2, (bx1, bx2, bx3) = plt.subplots(1, 3, figsize=(6.5, 2.38), constrained_layout=True)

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
            (bx1, "suite_a_3seed", "(a) 3-Seed Code/Ops (9B)"),
            (bx2, "suite_b_multihop_rag", "(b) MultiHop-RAG (9B)"),
        ):
            arms = run_9b[suite_key]["arms"]
            for arm_name, rec in arms.items():
                if arm_name not in colors:
                    continue
                ms = 8.5 if arm_name == "LMF-CLP" else 5.5
                y = rec["answerable_acc_pct"]
                lo, hi = rec["answerable_ci95"]
                panel_ax.errorbar(
                    rec["token_ratio"],
                    y,
                    yerr=[[max(0.0, y - lo)], [max(0.0, hi - y)]],
                    fmt=markers[arm_name],
                    color=colors[arm_name],
                    markersize=ms,
                    capsize=2.2,
                    elinewidth=0.9,
                    label=arm_name,
                    zorder=5 if arm_name == "LMF-CLP" else 4,
                )
            panel_ax.set_xlabel("Rel. total LLM tokens")
            if panel_ax is bx1:
                panel_ax.set_ylabel("Answerable acc. (%, 95% CI)")
                panel_ax.legend(loc="lower left", frameon=True, fontsize=5.6)
            panel_ax.set_title(title_str)
            panel_ax.grid(True, alpha=0.25)
            panel_ax.set_ylim(0, 105)

        arm_order = [
            "Isolated-Full",
            "Isolated-Full+Gate",
            "Mono-Lattice",
            "LMF-Summary",
            "LMF-BM25",
            "LMF-CLP-NoGate",
            "LMF-CLP",
        ]
        short_names = ["Full", "Full+G", "Mono", "Sum", "BM25", "CLP-NG", "CLP+G"]
        x2 = np.arange(len(arm_order))
        w2 = 0.36
        bar_colors = ["#4c78a8", "#f58518"]
        for idx_r, run in enumerate(runs[:2]):
            m_lbl = "4B" if "4B" in run["model_id"] else "9B"
            ferrs = [run["suite_a_3seed"]["arms"][a]["unlabelled_errors_forced"] for a in arm_order]
            offset = -w2 / 2 if idx_r == 0 else w2 / 2
            bx3.bar(x2 + offset, ferrs, width=w2, color=bar_colors[idx_r], label=m_lbl, alpha=0.90)

        bx3.set_xticks(x2)
        bx3.set_xticklabels(short_names, rotation=34, ha="right", fontsize=6.6)
        bx3.set_ylabel("Forced unmarked errors")
        bx3.set_title("(c) Forced errors (3 seeds)")
        bx3.grid(True, axis="y", alpha=0.25)
        bx3.legend(loc="upper right", frameon=True, fontsize=6.5)

        fig2.savefig(out_dir / "fig2_stageb_pareto.pdf")
        plt.close(fig2)

    print(f"Generated figures in {out_dir}")


if __name__ == "__main__":
    main()
