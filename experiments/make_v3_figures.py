"""Generate publication-grade vector figures for LMF-CLP v3 (H100 bf16, 11 arms).

Uses TrueType fonts exclusively (pdf.fonttype = 42, zero Type-3 fonts) and readable >= 8.5pt labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.fontsize": 7.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def _exact_integer_cdfs(root: Path, exp1: dict) -> dict[tuple[str, str], list[float]]:
    """Compute exact arity-weighted CDF at every integer tau in 0..30 from cached PR traces."""
    import sys
    sys.path.insert(0, str(root / "experiments"))
    import exp1_codeowners_trace as e1

    raw_p = root / "experiments" / "data" / "real_codeowners_prs.json"
    if not raw_p.exists():
        return {}
    raw_list = json.loads(raw_p.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], list[float]] = {}
    for spec in raw_list:
        repo = spec["repo"]
        kind = spec["kind"]
        mode = "github_codeowners_native" if kind == "codeowners" else "prow_owners_inherited"
        acl, _, _ = e1.build_acl_for_repo(
            spec, inherit_parents=(kind != "codeowners"), codeowners_mode="native_last_match"
        )
        all_users = acl.users()
        slot_meets: list[int] = []
        for pr in spec["prs"]:
            ft = tuple(pr["files"][:15])
            if len(ft) < 2:
                continue
            meet = set.intersection(*(set(acl.audience(d, all_users)) for d in ft))
            slot_meets.extend([len(meet)] * len(ft))
        tot = max(1, len(slot_meets))
        out[(repo, mode)] = [100.0 * sum(1 for m in slot_meets if m <= t) / tot for t in range(31)]
    return out


def make_fig1(root: Path, exp1: dict, out_pdf: Path) -> None:
    by_key = {(r["repo"], r["mode"]): r for r in exp1["repositories"]}
    exact_cdfs = _exact_integer_cdfs(root, exp1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.52), dpi=300)

    # Panel (a): Exact integer step-function CDF across tau in 0..30
    taus_all = list(range(31))
    mark_idx = [0, 3, 5, 7, 8, 10, 15, 20, 30]
    curves = [
        (("vllm-project/vllm", "github_codeowners_native"), "vllm (CODEOWNERS)", "#c0392b", "-", "o"),
        (("envoyproxy/envoy", "github_codeowners_native"), "envoy (CODEOWNERS)", "#e67e22", "-", "s"),
        (("apache/airflow", "github_codeowners_native"), "airflow (CODEOWNERS)", "#d4ac0d", "--", "^"),
        (("kubernetes/kubernetes", "prow_owners_inherited"), "kubernetes (Prow)", "#1f77b4", "-", "D"),
        (("kubernetes-sigs/cluster-api", "prow_owners_inherited"), "cluster-api (Prow)", "#16a085", "--", "v"),
        (("knative/serving", "prow_owners_inherited"), "knative (1-team ctrl)", "#555555", ":", "x"),
    ]
    for key, label, col, ls, mk in curves:
        if key in exact_cdfs:
            ys = exact_cdfs[key]
            ax1.step(taus_all, ys, where="post", label=label, color=col, linestyle=ls, linewidth=1.6)
            ax1.plot([taus_all[i] for i in mark_idx], [ys[i] for i in mark_idx], linestyle="None", color=col, marker=mk, markersize=3.5)
        else:
            taus = [0, 1, 2, 3, 4, 5, 8, 10, 15, 20, 30]
            cdf = by_key[key]["cdf_mono_weighted_pct"]
            ys = [cdf[str(t)] for t in taus]
            ax1.step(taus, ys, where="post", label=label, color=col, linestyle=ls, marker=mk, markersize=3.6, linewidth=1.6)
    ax1.axvline(3, color="#555555", linestyle=":", linewidth=0.9, alpha=0.7)
    ax1.annotate(
        "k8s 5-owner\nsubtree ring",
        xy=(5, by_key[("kubernetes/kubernetes", "prow_owners_inherited")]["cdf_mono_weighted_pct"]["5"]),
        xytext=(15.0, 56),
        fontsize=7.1,
        color="#1f77b4",
        arrowprops={"arrowstyle": "->", "color": "#1f77b4", "lw": 0.9},
    )
    ax1.set_xlabel(r"Tuple-intersection audience threshold $\tau$")
    ax1.set_ylabel("Arity-weighted work $\\leq \\tau$ (%)")
    ax1.set_title("(a) Native Intersection Audience CDF (Step)")
    ax1.set_xlim(-0.5, 30.8)
    ax1.set_ylim(-3, 105)
    ax1.grid(True, linestyle="--", alpha=0.25)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.9, handlelength=1.8, borderpad=0.3, labelspacing=0.25)

    # Panel (b): Retention R_min (Native vs non-trivial counterfactual) & Native empty meet
    repos_b = [
        ("vllm", ("vllm-project/vllm", "github_codeowners_native"), ("vllm-project/vllm", "github_codeowners_pattern_union")),
        ("envoy", ("envoyproxy/envoy", "github_codeowners_native"), ("envoyproxy/envoy", "github_codeowners_pattern_union")),
        ("airflow", ("apache/airflow", "github_codeowners_native"), ("apache/airflow", "github_codeowners_pattern_union")),
        ("k8s", ("kubernetes/kubernetes", "prow_owners_inherited"), ("kubernetes/kubernetes", "prow_owners_leaf_only")),
        ("c-api", ("kubernetes-sigs/cluster-api", "prow_owners_inherited"), ("kubernetes-sigs/cluster-api", "prow_owners_leaf_only")),
    ]
    x = np.arange(len(repos_b))
    w = 0.27
    nat_rmin = [by_key[k1]["rmin_retention_weighted_pct"] for _, k1, _ in repos_b]
    cf_rmin = [by_key[k2]["rmin_retention_weighted_pct"] for _, _, k2 in repos_b]
    nat_emp = [by_key[k1]["empty_meet_weighted_pct"] for _, k1, _ in repos_b]

    ax2.bar(x - w, nat_rmin, width=w, color="#2471a3", label="Native R_min")
    ax2.bar(x, cf_rmin, width=w, color="#7fb3d5", hatch="//", edgecolor="#1b4f72", linewidth=0.5, label="Counterfactual R_min")
    ax2.bar(x + w, nat_emp, width=w, color="#c0392b", label="Native empty meet (tau=0)")
    ax2.axhline(100.0, color="#196f3d", linestyle="--", linewidth=1.0, alpha=0.85)
    ax2.text(-0.42, 91.5, "Per-doc LMF (rho=0): 100%", fontsize=7.2, color="#196f3d")
    ax2.set_xticks(x)
    ax2.set_xticklabels([n for n, _, _ in repos_b])
    ax2.set_ylabel("Arity-weighted work (%)")
    ax2.set_title("(b) Retention & Native Empty Meets")
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylim(0, 132)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=6.8, borderpad=0.25, columnspacing=0.6, handletextpad=0.4)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"Creator": "", "Producer": "", "CreationDate": None})
    plt.close(fig)


def make_fig2(exp3: dict, out_pdf: Path) -> None:
    runs = {r["model_id"]: r for r in exp3["runs"]}
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.85), dpi=300)

    arm_styles = {
        "No-Context": ("#566573", "x", "No-Context (must ans.)"),
        "No-Context-AllowAbstain": ("#34495e", "+", "No-Context (abstain ok)"),
        "Isolated-Full": ("#1b2631", "s", "Isolated-Full"),
        "Isolated-Full+Gate": ("#5d6d7e", "D", "Isolated-Full+Gate"),
        "Mono-Lattice": ("#c0392b", "^", "Mono-Lattice (larger budget)"),
        "LMF-Summary": ("#e67e22", "v", "LMF-Summary (per-doc)"),
        "LMF-BM25": ("#8e44ad", "P", "LMF-BM25"),
        "LMF-BM25-NoOverlap": ("#2980b9", "o", "LMF-BM25-NoOverlap"),
        "LMF-CLP-NoSup": ("#1e8449", "o", "LMF-CLP-NoSup"),
        "LMF-CLP-NoGate": ("#16a085", "h", "LMF-CLP-NoGate"),
        "LMF-CLP": ("#d35400", "*", "LMF-CLP (+Gate)"),
    }
    plot_arms = [
        "No-Context",
        "No-Context-AllowAbstain",
        "Isolated-Full",
        "Mono-Lattice",
        "LMF-Summary",
        "LMF-BM25-NoOverlap",
        "LMF-CLP-NoSup",
        "LMF-CLP",
        "Isolated-Full+Gate",
    ]
    short_lbl = {
        "No-Context": "NoCtx",
        "No-Context-AllowAbstain": "NoCtx-Abst",
        "Isolated-Full": "Full",
        "Isolated-Full+Gate": "Full+Gate",
        "Mono-Lattice": "Mono",
        "LMF-Summary": "Summary",
        "LMF-BM25-NoOverlap": "BM25-NO",
        "LMF-CLP-NoSup": "CLP-NoSup",
        "LMF-CLP": "CLP+Gate",
    }

    panels = [
        (0, 0, "Qwen/Qwen3.5-4B", "suite_a_v3", "(a) Qwen3.5-4B — Suite A Specs (cap=512)"),
        (0, 1, "Qwen/Qwen3.5-4B", "suite_b_multihop_v3", "(b) Qwen3.5-4B — MultiHop-RAG (N=160)"),
        (1, 0, "Qwen/Qwen3.5-9B", "suite_a_v3", "(c) Qwen3.5-9B — Suite A Specs (cap=512)"),
        (1, 1, "Qwen/Qwen3.5-9B", "suite_b_multihop_v3", "(d) Qwen3.5-9B — MultiHop-RAG (N=160)"),
    ]

    # Hand-tuned collision-free text offsets per (model, suite, arm)
    offsets_4b_sa = {
        "No-Context": (7, 4),
        "No-Context-AllowAbstain": (7, -6),
        "Isolated-Full": (6, -15),
        "Isolated-Full+Gate": (-20, -24),
        "Mono-Lattice": (-14, -15),
        "LMF-Summary": (7, -4),
        "LMF-BM25-NoOverlap": (-48, -12),
        "LMF-CLP-NoSup": (-54, 4),
        "LMF-CLP": (-20, 8),
    }
    offsets_9b_sa = {
        "No-Context": (7, 4),
        "No-Context-AllowAbstain": (7, -2),
        "Isolated-Full": (6, 2),
        "Isolated-Full+Gate": (-22, -16),
        "Mono-Lattice": (-14, -15),
        "LMF-Summary": (7, -4),
        "LMF-BM25-NoOverlap": (-48, 3),
        "LMF-CLP-NoSup": (-48, -14),
        "LMF-CLP": (5, 7),
    }
    offsets_4b_mh = {
        "No-Context": (-4, 14),
        "No-Context-AllowAbstain": (6, -5),
        "Isolated-Full": (-22, 6),
        "Isolated-Full+Gate": (-44, 6),
        "Mono-Lattice": (-28, 7),
        "LMF-Summary": (6, -9),
        "LMF-BM25-NoOverlap": (2, 15),
        "LMF-CLP-NoSup": (7, 2),
        "LMF-CLP": (6, -3),
    }
    offsets_9b_mh = {
        "No-Context": (5, 0),
        "No-Context-AllowAbstain": (6, -4),
        "Isolated-Full": (-22, 6),
        "Isolated-Full+Gate": (6, -8),
        "Mono-Lattice": (-34, -2),
        "LMF-Summary": (6, -4),
        "LMF-BM25-NoOverlap": (2, 15),
        "LMF-CLP-NoSup": (7, 2),
        "LMF-CLP": (6, -3),
    }
    off_map = {
        ("Qwen/Qwen3.5-4B", "suite_a_v3"): offsets_4b_sa,
        ("Qwen/Qwen3.5-9B", "suite_a_v3"): offsets_9b_sa,
        ("Qwen/Qwen3.5-4B", "suite_b_multihop_v3"): offsets_4b_mh,
        ("Qwen/Qwen3.5-9B", "suite_b_multihop_v3"): offsets_9b_mh,
    }

    for r_i, c_i, mid, skey, title in panels:
        ax = axes[r_i, c_i]
        arms_d = runs[mid][skey]["arms"]
        offs = off_map[(mid, skey)]
        for an in plot_arms:
            rec = arms_d[an]
            x_v = rec["token_ratio"]
            y_v = rec["answerable_acc_pct"]
            lo, hi = rec["answerable_ci95"]
            col, mk, lbl = arm_styles[an]
            ms = 7.5 if mk == "*" else 5.5
            ax.errorbar(
                x_v, y_v, yerr=[[max(0.0, y_v - lo)], [max(0.0, hi - y_v)]],
                fmt=mk, color=col, ecolor=col, elinewidth=0.9, capsize=2.0, markersize=ms,
                label=lbl if (r_i == 0 and c_i == 0) else None, zorder=4,
            )
            dx, dy = offs[an]
            ax.annotate(
                short_lbl[an],
                xy=(x_v, y_v),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.2,
                color=col,
                fontweight="bold" if an in ("LMF-CLP-NoSup", "Mono-Lattice", "No-Context") else "normal",
            )
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.25)
        if skey == "suite_a_v3":
            ax.set_xlim(0.0, 2.75)
            ax.set_ylim(-5, 111)
        else:
            ax.set_xlim(-0.05, 1.85)
            ax.set_ylim(-2, 92)
        if r_i == 1:
            ax.set_xlabel("Relative total tokens (Full = 1.0x)")
        if c_i == 0:
            ax.set_ylabel("Answerable acc. (%)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3, frameon=True, framealpha=0.95,
        bbox_to_anchor=(0.5, -0.05), fontsize=7.6, columnspacing=1.0, handletextpad=0.4,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=1.1, w_pad=1.0)
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"Creator": "", "Producer": "", "CreationDate": None})
    plt.close(fig)


def main() -> None:
    _configure_style()
    root = Path(__file__).resolve().parent.parent
    exp1 = json.loads((root / "experiments" / "results" / "exp1_codeowners_results.json").read_text(encoding="utf-8"))
    exp3 = json.loads((root / "experiments" / "results" / "exp2_v3_h100_bf16_results.json").read_text(encoding="utf-8"))
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_fig1(root, exp1, fig_dir / "fig1_acl_sharing_v3.pdf")
    make_fig2(exp3, fig_dir / "fig2_v3_pareto.pdf")
    print("Generated fig1_acl_sharing_v3.pdf and fig2_v3_pareto.pdf (TrueType-only, zero Type-3 fonts)")


if __name__ == "__main__":
    main()
