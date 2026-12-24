"""Generate publication-grade vector figures for LMF-CLP v3 (H100 bf16, 11 arms).

Uses TrueType fonts exclusively (pdf.fonttype = 42, zero Type-3 fonts) with blank PDF metadata.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from export_v3_macros import MAIL_MODELS, _round_half_up_str, accuracy_comparisons, mail_summaries, news_outcomes, share_interval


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


def _exact_integer_cdfs(root: Path) -> dict[tuple[str, str], list[float]]:
    """Compute exact arity-weighted CDF at every integer tau in 0..30 from cached PR traces."""
    import sys
    sys.path.insert(0, str(root / "experiments"))
    import exp1_codeowners_trace as e1
    import exp1b_fixed_k_replay as e1b

    raw_p = root / "experiments" / "data" / "real_codeowners_prs.json"
    raw_list = json.loads(raw_p.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], list[float]] = {}
    for spec in raw_list:
        spec = e1b.listed_members_only(spec)
        repo = spec["repo"]
        kind = spec["kind"]
        is_codeowners = kind == "github_codeowners"
        mode = "github_codeowners_native" if is_codeowners else "prow_owners_inherited"
        acl, _, _ = e1.build_acl_for_repo(
            spec, inherit_parents=(not is_codeowners), codeowners_mode="native_last_match"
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


BLUE, ORANGE, AQUA, VIOLET, RED, GRAY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#a61e4d", "#8a8a8a", "#191919", "#666666"


def _quiet_axes(ax: plt.Axes, grid_axis: str) -> None:
    ax.grid(True, axis=grid_axis, color="#e4e4e4", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, color="#b5b5b5", labelcolor=INK)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#b5b5b5")


def make_roster_fig(root: Path, out_pdf: Path) -> None:
    """Share of file slots whose pull request has at most x people on every roster, one step line per repository."""
    cdfs = _exact_integer_cdfs(root)
    curves = [
        (("vllm-project/vllm", "github_codeowners_native"), "vllm", BLUE, "-"),
        (("envoyproxy/envoy", "github_codeowners_native"), "envoy", ORANGE, "-"),
        (("apache/airflow", "github_codeowners_native"), "airflow", AQUA, "-"),
        (("kubernetes/kubernetes", "prow_owners_inherited"), "kubernetes", VIOLET, "-"),
        (("kubernetes-sigs/cluster-api", "prow_owners_inherited"), "cluster-api", GRAY, "-"),
        (("knative/serving", "prow_owners_inherited"), "knative", GRAY, (0, (2, 1.4))),
    ]
    fig, ax = plt.subplots(figsize=(3.35, 2.35), dpi=300)
    for key, label, col, ls in curves:
        ax.step(range(31), cdfs[key], where="post", label=label, color=col, linestyle=ls, linewidth=1.6)
    _quiet_axes(ax, "y")
    ax.set_xlabel("People on every roster, at most", color=INK)
    ax.set_ylabel("File slots (%)", color=INK)
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.92, edgecolor="none", handlelength=1.8, labelspacing=0.28, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"Creator": "", "Producer": "", "CreationDate": None})
    plt.close(fig)


def make_token_fig(root: Path, out_pdf: Path) -> None:
    """News accuracy against total tokens. Color gives the family, a hollow marker means that the verifier runs."""
    res = root / "experiments" / "results"
    main_runs = {r["model_id"]: r["suite_b_multihop_v3"]["arms"] for r in json.loads((res / "exp2_v3_h100_bf16_results.json").read_text(encoding="utf-8"))["runs"]}
    controls = json.loads((res / "exp2_v4_controls_h100_bf16.json").read_text(encoding="utf-8"))["arms"]
    # result name: family color, marker, label, then where the label goes (x, y, alignment) for 4B and for 9B
    arms = {
        "No-Context": (GRAY, "o", "closed-book,\nmust answer", (0.0, 82.5, "left"), (0.0, 85.5, "left")),
        "No-Context-AllowAbstain": (GRAY, "o", "closed-book,\nmay abstain", (0.08, 38, "left"), (0.0, 28, "left")),
        "Isolated-Full": (INK, "s", "full text", (1.06, 80, "left"), (1.06, 78.5, "left")),
        "Isolated-Full+Gate": (INK, "s", "full text + verifier", (1.72, 22.5, "right"), (1.9, 16, "right")),
        "Mono-Lattice": (ORANGE, "^", "joint, initial", (1.39, 57, "left"), (1.42, 36.5, "left")),
        "LMF-Summary": (ORANGE, "v", "per file,\ninitial, long", (0.63, 56, "left"), (0.62, 52.5, "left")),
        "LMF-BM25-NoOverlap": (BLUE, "D", "chunks, spans", (0.4, 70.5, "left"), (0.4, 69.5, "left")),
        "LMF-CLP-NoSup": (BLUE, "o", "", (0, 0, "left"), (0, 0, "left")),
        "LMF-CLP": (BLUE, "o", "spans + filter + verifier", (0.6, 26, "center"), (0.55, 17, "center")),
        "LMF-Summary-Untrunc": (ORANGE, "v", "", (0, 0, "left"), (0, 0, "left")),
        "Mono-Lattice-Untrunc": (ORANGE, "^", "joint, long", (1.37, 66.5, "left"), (1.17, 49.5, "left")),
        "Mono-Lattice-Short": (ORANGE, "^", "joint,\ncompact", (1.08, 39.5, "left"), (1.04, 39, "right")),
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), dpi=300, sharey=True)
    for ax, model, title, spot in ((axes[0], "Qwen/Qwen3.5-4B", "(a) 4B", 3), (axes[1], "Qwen/Qwen3.5-9B", "(b) 9B", 4)):
        full_tokens = main_runs[model]["Isolated-Full"]["total_tokens"]
        for name, spec in arms.items():
            col, mk, label = spec[:3]
            rec = main_runs[model].get(name) or controls[model][name]
            tokens = rec["total_tokens"] if "total_tokens" in rec else rec["ingest_tokens"] + rec["query_tokens"]
            x, y, (lo, hi) = tokens / full_tokens, rec["answerable_acc_pct"], rec["answerable_ci95"]
            hollow = name in ("Isolated-Full+Gate", "LMF-CLP")
            ax.plot([x, x], [lo, hi], color=col, linewidth=0.8, alpha=0.45, zorder=2)
            ax.plot([x], [y], marker=mk, markersize=6, color=col, linestyle="None", zorder=4, markerfacecolor="white" if hollow else col,
                    markeredgecolor=col if hollow else "white", markeredgewidth=1.3 if hollow else 0.8)
            tx, ty, ha = spec[spot]
            ax.text(tx, ty, label, fontsize=7.6, color=INK, ha=ha, va="center", linespacing=1.05, zorder=5)
        _quiet_axes(ax, "both")
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlim(-0.05, 1.98)
        ax.set_xticks([0, 0.5, 1.0, 1.5])
        ax.set_ylim(0, 92)
        ax.set_xlabel("Total tokens, relative to full text", color=INK)
    axes[0].set_ylabel("Accuracy (%)", color=INK)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"Creator": "", "Producer": "", "CreationDate": None})
    plt.close(fig)


def make_audience_fig(root: Path, out_pdf: Path) -> None:
    """How often a joint entry has no reader but its owner, against the number of sources it merges."""
    res = root / "experiments" / "results"
    email = json.loads((res / "exp3_email_audience.json").read_text(encoding="utf-8"))
    sample = json.loads((res / "exp1c_repository_sample.json").read_text(encoding="utf-8"))
    ks = [2, 3, 5, 10]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.6), dpi=300, sharey=True, gridspec_kw={"width_ratios": [1.0, 1.62]})
    ring = {"markeredgecolor": "white", "markeredgewidth": 0.9}

    # Panel (a): windows of k messages; the two thread points sit at the mean thread length
    en, eu = email["enron"]["units"]["main"], email["eu_core"]["units"]["main"]
    similar = {f"similar_{key}": unit for key, unit in email["enron"]["similar_text"].items()}
    for units, stem, label, col, mk, dash in (
        (en, "recent", "Enron, consecutive", BLUE, "o", "-"),
        (similar, "similar", "Enron, similar text", RED, "v", (0, (3, 1.6))),
        (eu, "recent", "European, consecutive", AQUA, "s", "-"),
        (en, "folder", "Enron, topic folder", ORANGE, "^", "-"),
    ):
        pts = [units[f"{stem}_k{k}"] for k in ks]
        ax1.fill_between(ks, [100 * u["owner_only_ci95"][0] for u in pts], [100 * u["owner_only_ci95"][1] for u in pts], color=col, alpha=0.13, linewidth=0)
        ax1.plot(ks, [100 * u["owner_only"] for u in pts], color=col, marker=mk, markersize=6, linewidth=1.7, linestyle=dash, label=label, **ring)
    x_thr = email["enron"]["messages_per_thread"]["mean"]
    for unit, label, face in (("thread_random", "Enron, random sets", INK), ("thread", "Enron, threads", "white")):
        u = en[unit]
        y, (lo, hi) = 100 * u["owner_only"], (100 * v for v in u["owner_only_ci95"])
        ax1.errorbar([x_thr], [y], yerr=[[y - lo], [hi - y]], fmt="D", color=INK, markerfacecolor=face, markeredgecolor=INK,
                     markersize=5.2, elinewidth=1.0, label=label, zorder=5)
    ax1.set_title("(a) Email", loc="left", color=INK)
    ax1.set_ylabel("Owner-only share (%)", color=INK)

    # Panel (b): one dot per sampled repository, largest share first, each named beside its interval; the mean comes last
    rows = sorted((r for r in sample["repositories"] if r["main"]["n_prs"] >= 30), key=lambda r: (-r["main"]["lost_pct"], r["repo"].lower()))
    for x, r in enumerate(rows):
        y, lo, hi = r["main"]["lost_pct"], *share_interval(r["main"])
        known = r["repo"] in ("vllm-project/vllm", "apache/airflow")
        ax2.plot([x, x], [lo, hi], color=BLUE, linewidth=1.0, alpha=0.5, solid_capstyle="butt", zorder=2)
        ax2.plot([x], [y], marker="o", markersize=4.6, color=BLUE, markerfacecolor="white" if known else BLUE,
                 markeredgecolor=BLUE if known else "white", markeredgewidth=1.2 if known else 0.7, zorder=4, clip_on=False)
        name = {"home-assistant/core": "home-assistant", "tensorflow/models": "tensorflow/models"}.get(r["repo"], r["repo"].split("/")[1])
        above = hi < 58
        ax2.text(x, hi + 2.5 if above else lo - 2.5, name, rotation=90, fontsize=7.9, color=INK, ha="center", va="bottom" if above else "top")
    mean = sample["summary"]["main"]
    x = len(rows) + 0.8
    ax2.errorbar([x], [mean["mean"]], yerr=[[mean["mean"] - mean["ci95"][0]], [mean["ci95"][1] - mean["mean"]]], fmt="D", color=INK, markersize=5.2, elinewidth=1.2, zorder=5)
    ax2.text(x, mean["ci95"][1] + 2.5, "mean", rotation=90, fontsize=8.2, color=INK, ha="center", va="bottom", fontweight="bold")
    ax2.set_title("(b) Code review", loc="left", color=INK)

    for ax in (ax1, ax2):
        _quiet_axes(ax, "y")
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
    ax1.set_xticks(ks)
    ax1.set_xlim(1.6, 10.4)
    ax2.set_xticks([])
    ax2.set_xlim(-0.9, x + 0.9)
    ax1.set_xlabel("Messages merged into the entry", color=INK)
    ax2.set_xlabel(f"{len(rows)} popular repositories, largest share first", color=INK)
    ax1.legend(loc="lower right", fontsize=8, frameon=False, handlelength=1.9, labelspacing=0.28, borderaxespad=0.1)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"Creator": "", "Producer": "", "CreationDate": None})
    plt.close(fig)


def make_forest_fig(root: Path, out_pdf: Path) -> None:
    """Accuracy differences with 95% intervals over questions; the exact p-value over question groups ends each row."""
    comps = {(c["model"], c["suite"], c["left"], c["right"]): c for c in accuracy_comparisons(root)}
    name = {"Sa": "Specs", "Mh": "News", "FourB": "4B", "NineB": "9B", "Init": "initial", "Long": "long", "Short": "compact"}
    order = [(m, s) for s in ("Sa", "Mh") for m in ("FourB", "NineB")]
    left = [(f"{name[s]} {name[m]}, {name[b]}", (m, s, "{}", b)) for m, s in order for b in (("Init",) if s == "Sa" else ("Init", "Long", "Short"))]
    right = [(f"{name[s]} {name[m]}", (m, s, "Full", "{}")) for m, s in order]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95), dpi=300, gridspec_kw={"width_ratios": [1.4, 1.0]})
    style = {"Bm": (BLUE, "o", "Chunks"), "Ns": (ORANGE, "^", "Spans")}
    for ax, rows, title, (x0, x1), gap in (
        (axes[0], left, "(a) Retrieval minus joint summary", (-12, 48), 0.23),
        (axes[1], right, "(b) Full text minus retrieval", (-14, 24), 0.12),
    ):
        for i, (_, key) in enumerate(rows):
            for off, (tag, (col, mk, _)) in zip((gap, -gap), style.items()):
                y, c = len(rows) - 1 - i + off, comps[tuple(k.format(tag) for k in key)]
                ax.plot([c["lo"], c["hi"]], [y, y], color=col, linewidth=1.8, solid_capstyle="butt", zorder=3)
                ax.plot([c["diff"]], [y], color=col, marker=mk, markersize=6, linestyle="None", markeredgecolor="white", markeredgewidth=0.8, zorder=4)
                ax.text(1.02, y, _round_half_up_str(c["group_p"], 3), transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=INK)
        ax.text(1.02, len(rows) - 0.32, "group p", transform=ax.get_yaxis_transform(), va="bottom", fontsize=8, color=MUTED)
        _quiet_axes(ax, "x")
        ax.axvline(0, color=MUTED, linewidth=1.0, zorder=2)
        ax.set_yticks(range(len(rows) - 1, -1, -1))
        ax.set_yticklabels([label for label, _ in rows])
        ax.set_xlim(x0, x1)
        ax.set_ylim(-0.55, len(rows) - 0.4)
        ax.set_xlabel("Difference in accuracy (points)", color=INK)
        ax.set_title(title, loc="left", color=INK, pad=15)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [plt.Line2D([], [], color=c, marker=mk, linewidth=1.8, markersize=6, label=lbl, markeredgecolor="white") for c, mk, lbl in style.values()]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.045), columnspacing=2.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=1.4)
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"Creator": "", "Producer": "", "CreationDate": None})
    plt.close(fig)


def make_outcome_fig(root: Path, out_pdf: Path) -> None:
    """Answerable news questions split into right, declined and wrong replies, one stacked bar per method and model."""
    rows = news_outcomes(root)
    labels = [r["label"] for r in rows if r["model"] == "FourB"]
    parts = (("right", "Right", BLUE, "white"), ("declined", "Declined", "#d5d9e0", INK), ("wrong", "Wrong", ORANGE, INK))
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.25), dpi=300, sharey=True)
    for ax, model, title in ((axes[0], "FourB", "(a) 4B"), (axes[1], "NineB", "(b) 9B")):
        for i, r in enumerate(x for x in rows if x["model"] == model):
            start = 0
            for key, _, col, ink in parts:
                ax.barh(len(labels) - 1 - i, r[key], left=start, height=0.72, color=col, edgecolor="white", linewidth=1.0)
                beside = key == "wrong"  # these bars are too short to hold their count
                ax.text(122 if beside else start + r[key] / 2, len(labels) - 1 - i, str(r[key]), ha="left" if beside else "center", va="center", fontsize=8, color=ink)
                start += r[key]
        ax.set_yticks(range(len(labels) - 1, -1, -1))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlim(0, 140)
        ax.set_xticks([])
        ax.set_title(title, loc="left", color=INK, fontsize=9, pad=4)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col, label=lbl) for _, lbl, col, _ in parts]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.55, -0.035), handlelength=1.0, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.6, pad=0.3)
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"Creator": "", "Producer": "", "CreationDate": None})
    plt.close(fig)


def make_mail_fig(root: Path, out_pdf: Path) -> None:
    """Questions about real mail: what a colleague and the owner get from each store, one panel per model that has finished."""
    found = mail_summaries(root)
    names = {tag: model for model, tag in MAIL_MODELS}
    budget = next(iter(found.values()))["passages_with_a_fixed_room"]["tokens"]
    stores = (("joint", "Joint summary"), ("same_audience", "Same-audience summary"), ("per_message", "Per-message summaries"),
              ("passages", "Passages, matched length"), ("fixed_passages", f"Passages, {budget} tokens"), ("full", "Full text"))
    # Bars from top to bottom, with a gap before each group that also holds its heading
    bars, heads, y = [], [], 0.0
    for asker, head in (("colleague", "Colleague asks"), ("owner", "Owner asks")):
        heads.append((y, head))
        for store, label in stores:
            y -= 1.0
            bars.append((y, f"{asker}/{store}", label))
        y -= 1.25
    parts = (("right", "Right", BLUE, "white"), ("wrong", "Wrong", ORANGE, INK), ("declined", "Declined", "#d5d9e0", INK), ("no entry", "No entry", "white", MUTED))
    fig, axes = plt.subplots(1, len(found), figsize=(6.9, 2.45), dpi=300, sharey=True, squeeze=False)
    for n, (ax, (tag, d)) in enumerate(zip(axes[0], found.items())):
        for y, arm, _ in bars:
            start = 0.0
            for key, _, col, ink in parts:
                share = d["shares"][arm][key]["mean"]
                if share < 0.05:
                    continue
                empty = key == "no entry"  # nothing is stored for this reader, so the bar is only outlined
                ax.barh(y, share, left=start, height=0.78, color=col, edgecolor="#a8a8a8" if empty else "white", linewidth=0.6 if empty else 0.9,
                        linestyle=(0, (3, 2)) if empty else "-", zorder=2 if empty else 3)
                if share >= 6:
                    ax.text(start + share / 2, y - 0.03, _round_half_up_str(share, 0), ha="center", va="center", fontsize=7.8, color=ink, zorder=4)
                start += share
        ax.set_yticks([y for y, _, _ in bars])
        ax.set_yticklabels([label for _, _, label in bars], fontsize=8.2)
        for y, head in heads:
            ax.text(0, y, head, fontsize=8.2, fontweight="bold", color=INK, ha="left", va="center")
        ax.set_xlim(-0.6, 100.6)
        ax.set_ylim(bars[-1][0] - 0.6, 0.55)
        ax.set_xticks([])
        ax.set_title(f"({'abc'[n]}) {names[tag]}", loc="left", color=INK, fontsize=9, pad=3)
        ax.tick_params(length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=col, edgecolor="#a8a8a8" if key == "no entry" else col, linestyle="--" if key == "no entry" else "-",
                             linewidth=0.6, label=label) for key, label, col, _ in parts]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.2, bbox_to_anchor=(0.56, -0.045), handlelength=1.0, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0.03, 1, 1), w_pad=0.9, pad=0.3)
    fig.savefig(out_pdf, bbox_inches="tight", metadata={"Creator": "", "Producer": "", "CreationDate": None})
    plt.close(fig)


def main() -> None:
    _configure_style()
    root = Path(__file__).resolve().parent.parent
    fig_dir = root / "paper" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    make_roster_fig(root, fig_dir / "fig_common_reviewers.pdf")
    make_token_fig(root, fig_dir / "fig_news_tokens.pdf")
    make_audience_fig(root, fig_dir / "fig_owner_only.pdf")
    make_forest_fig(root, fig_dir / "fig_accuracy_differences.pdf")
    make_outcome_fig(root, fig_dir / "fig_news_outcomes.pdf")
    if mail_summaries(root):
        make_mail_fig(root, fig_dir / "fig_mail_answers.pdf")
    print(f"Wrote {6 if mail_summaries(root) else 5} figures to {fig_dir} (TrueType-only, zero Type-3 fonts)")


if __name__ == "__main__":
    main()
