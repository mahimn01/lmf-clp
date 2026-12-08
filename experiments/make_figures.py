"""Generate vector PDF figures for the LMF-CLP paper from committed JSON artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    exp1_path = root / "experiments" / "results" / "exp1_real_trace.json"
    default_exp2 = root / "experiments" / "results" / "exp2_confirmatory_s20261208.json"
    if not default_exp2.exists():
        default_exp2 = root / "experiments" / "results" / "exp2_stageb_amended.json"
    exp2_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_exp2
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else (root / "paper" / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "legend.fontsize": 7.3,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
        }
    )

    # Figure 1: (a) 10,000-user Private-Doc Sweep, (b) Real GitHub PR Co-Access Trace
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.45), constrained_layout=True)

    privs = [5, 20, 30, 40, 50, 60]
    mono_vals = [40.8, 50.2, 59.3, 66.9, 78.7, 81.3]
    armb_vals = [68.0, 78.6, 75.7, 82.4, 88.4, 88.0]
    m1_vals = [4.5, 14.7, 21.9, 32.8, 45.7, 50.9]
    lmf_vals = [10.3, 19.9, 27.5, 37.7, 50.3, 55.1]

    ax1.axhline(50.0, color="#555555", linestyle="--", linewidth=0.9, label="50% reference")
    ax1.plot(privs, armb_vals, marker="s", markersize=3.8, linewidth=1.2, color="#8c564b", label="Group cover")
    ax1.plot(privs, mono_vals, marker="o", markersize=3.8, linewidth=1.3, color="#d62728", label="Monolithic meet")
    ax1.plot(privs, lmf_vals, marker="^", markersize=4.2, linewidth=1.5, color="#1f77b4", label=r"LMF $M_2$ ($\rho=0.15$)")
    ax1.plot(privs, m1_vals, marker=".", markersize=4.0, linewidth=1.0, linestyle=":", color="#2ca02c", label=r"Doc floor $M_1$")
    ax1.set_xlabel("Private-document share (%)")
    ax1.set_ylabel("Narrow-audience work (%)")
    ax1.set_title("(a) 10,000-user org sweep (5 seeds)")
    ax1.set_ylim(0, 96)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="lower right", frameon=True)

    exp1 = json.loads(exp1_path.read_text(encoding="utf-8"))
    pol_labels = ["Open-Core", "Subsystem", "Least-Priv"]
    x = np.arange(len(pol_labels))
    w = 0.25
    mono_p = [p["mono_narrow_pct"] for p in exp1["policies"]]
    m1_p = [p["lmf_m1_doc_narrow_pct"] for p in exp1["policies"]]
    m2_p = [p["lmf_m2_narrow_pct_by_rho"]["0.15"] for p in exp1["policies"]]

    ax2.axhline(50.0, color="#555555", linestyle="--", linewidth=0.9)
    ax2.bar(x - w, mono_p, width=w, color="#d62728", alpha=0.88, label="Monolithic / Cover")
    ax2.bar(x, m2_p, width=w, color="#1f77b4", alpha=0.90, label=r"LMF $M_2$ ($\rho=0.15$)")
    ax2.bar(x + w, m1_p, width=w, color="#2ca02c", alpha=0.85, label=r"Doc floor $M_1$")
    ax2.set_xticks(x)
    ax2.set_xticklabels(pol_labels)
    ax2.set_ylabel("Narrow-audience work (%)")
    ax2.set_title("(b) PR co-access + overlaid ACLs")
    ax2.set_ylim(0, 90)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper left", frameon=True)

    fig.savefig(out_dir / "fig1_acl_sharing.pdf")
    plt.close(fig)

    # Figure 2: 3-panel Stage B End-to-End Pareto (4B, 9B) & Forced Unlabelled Errors
    if exp2_path.exists():
        exp2 = json.loads(exp2_path.read_text(encoding="utf-8"))
        fig2, (bx1, bx2, bx3) = plt.subplots(1, 3, figsize=(6.5, 2.35), constrained_layout=True)

        colors = {
            "Isolated-Full": "#5f6368",
            "Mono-Lattice": "#ff7f0e",
            "LMF-Summary": "#d62728",
            "LMF-CLP-NoGate": "#9467bd",
            "Isolated-CLP": "#2ca02c",
            "LMF-CLP": "#1f77b4",
        }
        markers = {
            "Isolated-Full": "o",
            "Mono-Lattice": "D",
            "LMF-Summary": "v",
            "LMF-CLP-NoGate": "s",
            "Isolated-CLP": "^",
            "LMF-CLP": "*",
        }

        for panel_ax, run, panel_tag in zip((bx1, bx2), exp2["runs"][:2], ("(a)", "(b)")):
            arms = run["arms"]
            for arm_name, rec in arms.items():
                if arm_name not in colors:
                    continue
                ms = 9.0 if arm_name == "LMF-CLP" else 5.8
                panel_ax.scatter(
                    rec["token_ratio_vs_isolated"],
                    rec["answerable_acc_pct"],
                    color=colors[arm_name],
                    marker=markers[arm_name],
                    s=ms**2,
                    label=arm_name,
                    zorder=5 if arm_name == "LMF-CLP" else 4,
                )
            short_m = run["model_id"].split("/")[-1].replace("-4bit", "")
            panel_ax.set_xlabel("Rel. LLM tokens")
            if panel_tag == "(a)":
                panel_ax.set_ylabel("Answerable acc. (%)")
            panel_ax.set_title(f"{panel_tag} {short_m}")
            panel_ax.set_xlim(0.50, 1.16)
            panel_ax.set_ylim(0, 106)
            panel_ax.grid(True, alpha=0.25)
            if panel_tag == "(a)":
                panel_ax.legend(loc="center left", frameon=True, fontsize=6.0)

        arm_order = [
            a
            for a in ["Isolated-Full", "Mono-Lattice", "LMF-Summary", "LMF-CLP-NoGate", "Isolated-CLP", "LMF-CLP"]
            if a in exp2["runs"][0]["arms"]
        ]
        short_map = {
            "Isolated-Full": "Iso-Full",
            "Mono-Lattice": "Mono",
            "LMF-Summary": "LMF-Sum",
            "LMF-CLP-NoGate": "NoGate",
            "Isolated-CLP": "Iso-CLP",
            "LMF-CLP": "LMF-CLP",
        }
        short_names = [short_map[a] for a in arm_order]
        x2 = np.arange(len(arm_order))
        w2 = 0.35
        bar_colors = ["#4c78a8", "#f58518"]
        for idx_r, run in enumerate(exp2["runs"][:2]):
            m_label = run["model_id"].split("/")[-1].replace("Qwen3.5-", "").replace("-4bit", "")
            fabs = [run["arms"][a]["unlabelled_errors_forced"] for a in arm_order]
            offset = -w2 / 2 if idx_r == 0 else w2 / 2
            bx3.bar(x2 + offset, fabs, width=w2, color=bar_colors[idx_r], label=f"{m_label}", alpha=0.90)

        bx3.set_xticks(x2)
        bx3.set_xticklabels(short_names, rotation=32, ha="right", fontsize=6.8)
        bx3.set_ylabel("Forced unlabelled err.")
        bx3.set_title("(c) Forced errors")
        bx3.grid(True, axis="y", alpha=0.25)
        bx3.legend(loc="upper right", frameon=True, fontsize=6.8)

        fig2.savefig(out_dir / "fig2_stageb_pareto.pdf")
        plt.close(fig2)
        print(f"Generated figures in {out_dir}")


if __name__ == "__main__":
    main()
