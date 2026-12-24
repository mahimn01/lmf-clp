"""Export LaTeX macros from committed JSON artifacts (Exp1 + Exp2 v3 H100 bf16 + v4 controls + v2 audit trail).

Computes statistics, paired McNemar/Holm families, exact sign-flip sensitivities, and scoring
diagnostics directly from primary JSON logs and cached PR/query manifests.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import stats as sp_stats


def _grouped(x: float, digits: int = 0) -> str:
    """1234.5 -> 1{,}234.5, so that LaTeX math mode adds no space after the comma."""
    return f"{x:,.{digits}f}".replace(",", "{,}")


def _round_half_up_str(val: float, places: int) -> str:
    q = Decimal("1") if places == 0 else Decimal("1." + "0" * places)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def _extract_plain_final(raw_text: str) -> str:
    """Exact production FINAL: extractor shared with exp2_v2_overhaul_mlx.extract_plain_final."""
    txt = raw_text.strip()
    matches = list(re.finditer(r"FINAL\s*:\s*(.+)$", txt, flags=re.IGNORECASE | re.MULTILINE))
    if matches:
        return matches[-1].group(1).strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    m = len(pvals)
    ordered = sorted(pvals.items(), key=lambda kv: kv[1])
    out: dict[str, float] = {}
    running = 0.0
    for rank, (k, pv) in enumerate(ordered):
        running = max(running, min(1.0, pv * (m - rank)))
        out[k] = running
    return out


def _exact_sign_flip_p(diffs: list[int]) -> float:
    """Exact two-sided paired sign-flip p-value via integer-sum dynamic programming."""
    nz = [abs(int(d)) for d in diffs if int(d) != 0]
    if not nz:
        return 1.0
    obs = abs(sum(int(d) for d in diffs))
    dp: dict[int, int] = {0: 1}
    for v in nz:
        nxt: dict[int, int] = defaultdict(int)
        for s, cnt in dp.items():
            nxt[s + v] += cnt
            nxt[s - v] += cnt
        dp = nxt
    tot = 1 << len(nz)
    ge = sum(cnt for s, cnt in dp.items() if abs(s) >= obs)
    return ge / tot


def _paired_boot_ci_pct(a: list[bool], b: list[bool], n_boot: int = 10000, seed: int = 20261215) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = 100.0 * d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _round_half_up_int(val: float) -> int:
    return int(math.floor(val + 0.5))


def _fmt_p(p: float) -> str:
    if p <= 0.0 or p < 1e-6:
        return "< 10^{-6}"
    if p < 1e-3:
        s = f"{p:.1e}"
        mant_s, exp_s = s.split("e")
        return f"= {float(mant_s):.1f} \\times 10^{{{int(exp_s)}}}"
    return f"= {_round_half_up_str(p, 3)}"  # 0.0625, the smallest p-value of some group tests, prints as 0.063


def _mcnemar_p(flags_a: list[bool], flags_b: list[bool]) -> float:
    b01 = sum(1 for a, b in zip(flags_a, flags_b) if (not a) and b)
    b10 = sum(1 for a, b in zip(flags_a, flags_b) if a and (not b))
    nd = b01 + b10
    if nd == 0:
        return 1.0
    return float(sp_stats.binomtest(min(b01, b10), nd, 0.5, alternative="two-sided").pvalue)


NUM_WORD = {2: "Two", 3: "Three", 5: "Five", 10: "Ten"}
RETRIEVAL_ARMS = {"Bm": "LMF-BM25-NoOverlap", "Ns": "LMF-CLP-NoSup"}  # chunks, spans


def _pct(x: float, places: int = 1) -> str:
    return _round_half_up_str(100.0 * x, places)


def _news_clusters(manifest: dict[str, Any]) -> dict[str, int]:
    """Number each answerable news question by its group; questions linked by any chain of shared articles share one."""
    docs = {q: set(r["required_docs"]) for q, r in manifest["queries"].items() if r["answerable"]}
    group: dict[str, int] = {}
    for q in sorted(docs):
        if q in group:
            continue
        gid, stack = len(set(group.values())), [q]
        while stack:
            cur = stack.pop()
            if cur not in group:
                group[cur] = gid
                stack += [o for o in docs if o not in group and docs[o] & docs[cur]]
    return group


# Methods shown in the right/declined/wrong figure for news: macro tag, label, results file (3 = main runs, 4 = controls), arm
NEWS_METHODS = (
    ("Full", "Full text", 3, "Isolated-Full"),
    ("Init", "Joint, initial", 3, "Mono-Lattice"),
    ("Long", "Joint, long", 4, "Mono-Lattice-Untrunc"),
    ("Short", "Joint, compact", 4, "Mono-Lattice-Short"),
    ("Sum", "Per-file, long", 4, "LMF-Summary-Untrunc"),
    ("Bm", "Chunks", 3, "LMF-BM25-NoOverlap"),
    ("Ns", "Spans", 3, "LMF-CLP-NoSup"),
)


def _outcome(row: dict[str, Any]) -> str:
    """A reply to an answerable question is right, declined (a recognized refusal) or wrong."""
    return "right" if row["correct_allowed"] else "declined" if row["abstained_allowed"] else "wrong"


def _converted_answers() -> dict[str, str]:
    """Two specification templates set seconds against minutes or hours and expect an answer from the bare numbers.
    This gives the answers a reader gets by converting the units first: T05 subtracts minutes from a timeout in
    seconds, and T06 asks whether a timeout of at most a few minutes exceeds a grace period of hours."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import exp2_v2_overhaul_mlx as v2

    out = {}
    for seed in range(101, 106):
        _, docs, _, questions, _ = v2.build_suite_a_v2_seed(seed)
        for q in questions:
            if q.template_id == "T05":
                minutes = int(re.search(r"INCIDENT_ESCALATION_MIN: (\d+)", docs[q.doc_ids[1]]).group(1))
                out[q.qid] = str(int(q.gold_answer) - 59 * minutes)
            elif q.template_id == "T06":
                out[q.qid] = "No"
    return out


def lenient_grader() -> Callable[[dict[str, Any]], str]:
    """The same grading with three mercies: two aliases on news, converted units on two templates, and short denials
    such as "not found" counted as declining."""
    converted = _converted_answers()
    denial = re.compile(r"not (?:mentioned|found|configured|specified)(?: in (?:the )?(?:provided )?(?:context|text))?\.?", re.I)

    def grade(row: dict[str, Any]) -> str:
        first = _outcome(row)
        if first != "wrong":
            return first
        reply = _extract_plain_final(row["pred_allowed"]).replace("\u2212", "-").strip()
        plain = lambda text: " ".join(re.findall(r"[a-z0-9]+", text.lower()))
        if {plain(reply), plain(row["gold"])} in ({"true", "yes"}, {"alameda", "alameda research"}):
            return "right"
        if row["qid"] in converted:
            found = re.findall(r"\b(yes|no)\b", reply.lower())[:1] or re.findall(r"-?\d+", reply.replace(",", ""))[-1:]
            if found == [converted[row["qid"]].lower()]:
                return "right"
        return "declined" if denial.fullmatch(reply) else "wrong"

    return grade


def news_outcomes(root: Path) -> list[dict[str, Any]]:
    """Counts of right, declined and wrong replies on the 120 answerable news questions, per model and method."""
    res = root / "experiments" / "results"
    rows3 = {r["model_id"]: r for r in json.loads((res / "exp2_v3_h100_bf16_results_rows.json").read_text(encoding="utf-8"))}
    rows4 = json.loads((res / "exp2_v4_controls_rows.json").read_text(encoding="utf-8"))
    out = []
    for mid, mtag in (("Qwen/Qwen3.5-4B", "FourB"), ("Qwen/Qwen3.5-9B", "NineB")):
        for tag, label, run, arm in NEWS_METHODS:
            rows = rows4[mid][arm] if run == 4 else [r for r in rows3[mid]["multihop_rag_rows"] if r["arm"] == arm]
            counts = Counter(_outcome(r) for r in rows if r["answerable"])
            out.append({"model": mtag, "tag": tag, "label": label, **{k: counts[k] for k in ("right", "declined", "wrong")}})
    return out


def accuracy_comparisons(
    root: Path, outcome: str = "right", grade: Callable[[dict[str, Any]], str] = _outcome
) -> list[dict[str, Any]]:
    """Paired accuracy differences on answerable questions, tested question by question and by groups of related questions.
    With outcome="wrong" it compares how often two methods answer wrongly instead. `grade` sorts each reply.

    Covers per-file retrieval minus every joint summary, full text minus retrieval, full text minus joint summaries, and
    per-file minus joint summaries. Groups are question templates for specifications and shared articles for news. News
    has only nine groups, too few for a bootstrap over groups, so groups get an exact sign-flip test and no interval.
    """
    res = root / "experiments" / "results"
    rows3 = {r["model_id"]: r for r in json.loads((res / "exp2_v3_h100_bf16_results_rows.json").read_text(encoding="utf-8"))}
    rows4 = json.loads((res / "exp2_v4_controls_rows.json").read_text(encoding="utf-8"))
    news_group = _news_clusters(json.loads((res / "multihop_rag_qtuple_manifest.json").read_text(encoding="utf-8")))

    def hits(rows: list[dict[str, Any]], arm: str | None = None) -> dict[str, bool]:
        return {r["qid"]: grade(r) == outcome for r in rows if r["answerable"] and arm in (None, r["arm"])}

    out: list[dict[str, Any]] = []
    for mid, mtag in (("Qwen/Qwen3.5-4B", "FourB"), ("Qwen/Qwen3.5-9B", "NineB")):
        for suite, rows in (("Sa", rows3[mid]["suite_a_rows"]), ("Mh", rows3[mid]["multihop_rag_rows"])):
            template = {r["qid"]: r["template_id"] for r in rows if r["answerable"]} if suite == "Sa" else news_group
            joint = {"Init": hits(rows, "Mono-Lattice")}
            pairs = []
            if suite == "Mh":
                joint["Long"] = hits(rows4[mid]["Mono-Lattice-Untrunc"])
                joint["Short"] = hits(rows4[mid]["Mono-Lattice-Short"])
                pairs.append(("Sum", hits(rows4[mid]["LMF-Summary-Untrunc"]), "Long", joint["Long"]))
            full = hits(rows, "Isolated-Full")
            for tag, arm in RETRIEVAL_ARMS.items():
                pairs += [(tag, hits(rows, arm), base, vec) for base, vec in joint.items()]
                pairs.append(("Full", full, tag, hits(rows, arm)))
            pairs += [("Full", full, base, vec) for base, vec in joint.items()]
            for left, a, right, b in pairs:
                if a.keys() != b.keys() or a.keys() != template.keys():
                    raise RuntimeError(f"Question sets differ: {mid} {suite} {left} vs {right}")
                qids = sorted(a)
                va, vb = [a[q] for q in qids], [b[q] for q in qids]
                sums: dict[Any, int] = defaultdict(int)
                for q in qids:
                    sums[template[q]] += int(a[q]) - int(b[q])
                size = Counter(template[q] for q in qids)
                lo, hi = _paired_boot_ci_pct(va, vb)
                out.append({
                    "model": mtag, "suite": suite, "left": left, "right": right, "n": len(qids), "groups": len(sums),
                    "diff": 100.0 * (sum(va) - sum(vb)) / len(qids), "lo": lo, "hi": hi,
                    "p": _mcnemar_p(va, vb), "group_p": _exact_sign_flip_p(list(sums.values())),
                    # The smallest difference that is left when any one group is dropped
                    "without_one": min(100.0 * (sum(sums.values()) - s) / (len(qids) - size[g]) for g, s in sums.items()),
                })
    return out


def _comparison_macros(comps: list[dict[str, Any]]) -> list[str]:
    """One set of macros per comparison, e.g. \\frNineBMhNsLongD, plus counts over retrieval minus joint summary."""
    lines = []
    for c in comps:
        p = f"\\newcommand{{\\fr{c['model']}{c['suite']}{c['left']}{c['right']}"
        for suf, key in (("D", "diff"), ("Lo", "lo"), ("Hi", "hi")):
            lines.append(f"{p}{suf}}}{{{c[key]:+.1f}}}")
        for suf, key in (("P", "p"), ("GP", "group_p")):
            text = _fmt_p(c[key])
            lines += [f"{p}{suf}}}{{{text}}}", f"{p}{suf}T}}{{{text.removeprefix('= ')}}}"]
    main16 = [c for c in comps if c["left"] in RETRIEVAL_ARMS and c["right"] in ("Init", "Long", "Short")]
    counts = {
        "frTotal": len(main16),
        "frAhead": sum(c["diff"] > 0 for c in main16),
        "frItemSig": sum(c["p"] < 0.05 for c in main16),
        "frGroupSig": sum(c["group_p"] < 0.05 for c in main16),
    }
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in counts.items()]
    lines.append(f"\\newcommand{{\\frWorstLo}}{{{min(c['lo'] for c in main16):+.1f}}}")
    # The smallest p that the group test can give on news, after Holm's correction multiplies it by the number of comparisons
    news_groups = next(c["groups"] for c in main16 if c["suite"] == "Mh")
    lines.append(f"\\newcommand{{\\frNewsMinHolmP}}{{{len(main16) * 2 / 2 ** news_groups:.2f}}}")
    # Smallest and largest retrieval gain, and how far full text leads spans in the settings where it leads
    full_lead = [c["diff"] for c in comps if (c["left"], c["right"]) == ("Full", "Ns") and c["diff"] > 0]
    for name, value in (
        ("frMinD", min(c["diff"] for c in main16)), ("frMaxD", max(c["diff"] for c in main16)),
        ("frFullLeadMin", min(full_lead)), ("frFullLeadMax", max(full_lead)),
    ):
        lines.append(f"\\newcommand{{\\{name}}}{{{_round_half_up_str(value, 1)}}}")
    return lines


def _wrong_answer_macros(root: Path) -> list[str]:
    """News only: \\oc + model + method + R, D, W, Prec (right among answered) or Net (right minus wrong),
    and counts over the wrong-answer comparisons with joint summaries."""
    lines = []
    for o in news_outcomes(root):
        p = f"\\newcommand{{\\oc{o['model']}{o['tag']}"
        lines += [f"{p}{suf}}}{{{o[key]}}}" for suf, key in (("R", "right"), ("D", "declined"), ("W", "wrong"))]
        lines.append(f"{p}Prec}}{{{_round_half_up_str(100.0 * o['right'] / (o['right'] + o['wrong']), 1)}}}")
        lines.append(f"{p}Net}}{{{o['right'] - o['wrong']}}}")
    comps = [
        c for c in accuracy_comparisons(root, "wrong")
        if c["suite"] == "Mh" and c["left"] in RETRIEVAL_ARMS and c["right"] in ("Init", "Long", "Short")
    ]
    for name, value in (
        ("wrTotal", len(comps)), ("wrMore", sum(c["diff"] > 0 for c in comps)), ("wrItemSig", sum(c["p"] < 0.05 for c in comps)),
        ("wrGroupSig", sum(c["group_p"] < 0.05 for c in comps)),
        ("wrMinD", _round_half_up_str(min(c["diff"] for c in comps), 1)), ("wrMaxD", _round_half_up_str(max(c["diff"] for c in comps), 1)),
        ("wrMinGP", f"{min(c['group_p'] for c in comps):.3f}"),
    ):
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    return lines


def _both_gradings_macros(root: Path) -> list[str]:
    """The paper's headline counts as graded (\\gA...) and under the lenient grading (\\gL...). Exploratory."""
    lines = []
    lenient = lenient_grader()
    for tag, grade in (("A", _outcome), ("L", lenient)):
        right, wrong = accuracy_comparisons(root, "right", grade), accuracy_comparisons(root, "wrong", grade)
        joint = lambda comps, suite=None: [
            c for c in comps
            if c["left"] in RETRIEVAL_ARMS and c["right"] in ("Init", "Long", "Short") and suite in (None, c["suite"])
        ]
        gains, errors = joint(right), joint(wrong, "Mh")
        key = lambda c: c["model"] + c["suite"] + c["left"] + c["right"]
        by_question, by_group = (_holm({key(c): c[p] for c in gains}) for p in ("p", "group_p"))  # corrected for all 16
        full = [c for c in right if (c["left"], c["right"]) == ("Full", "Ns")]
        net = [r["diff"] - w["diff"] for r, w in zip(joint(right, "Mh"), errors)]
        assert [(c["model"], c["left"], c["right"]) for c in joint(right, "Mh")] == [(c["model"], c["left"], c["right"]) for c in errors]
        for name, value in (
            ("Ahead", sum(c["diff"] > 0 for c in gains)), ("ItemSig", sum(c["p"] < 0.05 and c["diff"] > 0 for c in gains)),
            ("GroupSig", sum(c["group_p"] < 0.05 and c["diff"] > 0 for c in gains)),
            ("ItemHolm", sum(by_question[key(c)] < 0.05 and c["diff"] > 0 for c in gains)),
            ("GroupHolm", sum(by_group[key(c)] < 0.05 and c["diff"] > 0 for c in gains)),
            ("GroupHolmP", f"{min(by_group.values()):.3f}"),
            ("Stay", sum(c["without_one"] > 0 for c in gains)),
            ("Min", f"{min(c['diff'] for c in gains):+.1f}"), ("Max", f"{max(c['diff'] for c in gains):+.1f}"),
            ("NewsAhead", sum(c["diff"] > 0 for c in joint(right, "Mh"))),
            ("NewsItemSig", sum(c["p"] < 0.05 and c["diff"] > 0 for c in joint(right, "Mh"))),
            ("WrongMore", sum(c["diff"] > 0 for c in errors)), ("WrongItemSig", sum(c["p"] < 0.05 for c in errors)),
            ("WrongGroupSig", sum(c["group_p"] < 0.05 for c in errors)), ("WrongGroupMinP", f"{min(c['group_p'] for c in errors):.3f}"),
            ("WrongMin", f"{min(c['diff'] for c in errors):+.1f}"), ("WrongMax", f"{max(c['diff'] for c in errors):+.1f}"),
            ("NetAhead", sum(d > 1e-9 for d in net)),
            ("FullLead", sum(c["diff"] > 0 for c in full)), ("FullGroupSig", sum(c["group_p"] < 0.05 for c in full)),
        ):
            lines.append(f"\\newcommand{{\\g{tag}{name}}}{{{value}}}")
        # Specifications: right answers of 120 for the four methods in the figure
        rows3 = json.loads((root / "experiments/results/exp2_v3_h100_bf16_results_rows.json").read_text(encoding="utf-8"))
        for m in rows3:
            mtag = "FourB" if m["model_id"].endswith("4B") else "NineB"
            for arm, atag in (("Isolated-Full", "Full"), ("Mono-Lattice", "Init"), ("LMF-BM25-NoOverlap", "Bm"), ("LMF-CLP-NoSup", "Ns")):
                n = sum(grade(r) == "right" for r in m["suite_a_rows"] if r["arm"] == arm and r["answerable"])
                lines.append(f"\\newcommand{{\\g{tag}Sa{mtag}{atag}}}{{{n}}}")
            # News: right answers of 120 without any article, and with the two retrieval methods
            for arm, atag in (("No-Context", "NoCtx"), ("LMF-BM25-NoOverlap", "Bm"), ("LMF-CLP-NoSup", "Ns")):
                n = sum(grade(r) == "right" for r in m["multihop_rag_rows"] if r["arm"] == arm and r["answerable"])
                lines.append(f"\\newcommand{{\\g{tag}Mh{mtag}{atag}}}{{{n}}}")

    # Which marks the lenient grading changes, over all replies to answerable questions by methods that see documents
    rows4 = json.loads((root / "experiments/results/exp2_v4_controls_rows.json").read_text(encoding="utf-8"))
    replies = [("Units", r) for m in rows3 for r in m["suite_a_rows"]] + [("Alias", r) for m in rows3 for r in m["multihop_rag_rows"]]
    replies += [("Alias", r) for arms in rows4.values() for a in ("Mono-Lattice-Untrunc", "Mono-Lattice-Short", "LMF-Summary-Untrunc") for r in arms[a]]
    replies = [(kind, r) for kind, r in replies if r["answerable"] and not r["arm"].startswith("No-Context")]
    wrong = [(kind, lenient(r)) for kind, r in replies if _outcome(r) == "wrong"]
    changed = Counter(kind if new == "right" else "Denial" for kind, new in wrong if new != "wrong")
    for name, value in (("Replies", _grouped(len(replies))), ("Wrong", len(wrong)), ("Units", changed["Units"]), ("Alias", changed["Alias"]),
                        ("Denial", changed["Denial"]), ("Fixed", changed["Units"] + changed["Alias"])):
        lines.append(f"\\newcommand{{\\gc{name}}}{{{value}}}")
    return lines


def _verifier_news_macros(root: Path) -> list[str]:
    """What the verifier does to right and wrong news answers: \\vn + model + Full/Ns + W, R, P (share right among
    those answered), each without (A) and with (B) the verifier, and GP, the group test on the wrong answers. The test by
    question belongs to the family of 13 per model and is exported as \\Mh...PFerr."""
    rows3 = json.loads((root / "experiments/results/exp2_v3_h100_bf16_results_rows.json").read_text(encoding="utf-8"))
    group = _news_clusters(json.loads((root / "experiments/results/multihop_rag_qtuple_manifest.json").read_text(encoding="utf-8")))
    lines = []
    for m in rows3:
        mtag = "FourB" if m["model_id"].endswith("4B") else "NineB"
        for tag, before, after in (("Full", "Isolated-Full", "Isolated-Full+Gate"), ("Ns", "LMF-CLP-NoGate", "LMF-CLP")):
            got = [{r["qid"]: _outcome(r) for r in m["multihop_rag_rows"] if r["arm"] == arm and r["answerable"]} for arm in (before, after)]
            p = f"\\newcommand{{\\vn{mtag}{tag}"
            for side, out in zip("AB", got):
                n = Counter(out.values())
                lines += [f"{p}W{side}}}{{{n['wrong']}}}", f"{p}R{side}}}{{{n['right']}}}",
                          f"{p}P{side}}}{{{_round_half_up_str(100.0 * n['right'] / (n['right'] + n['wrong']), 1)}}}"]
            sums: dict[int, int] = defaultdict(int)
            for q in got[0]:
                sums[group[q]] += (got[0][q] == "wrong") - (got[1][q] == "wrong")
            lines.append(f"{p}GP}}{{{_fmt_p(_exact_sign_flip_p(list(sums.values())))}}}")
    return lines


def _earlier_round_macros(root: Path) -> list[str]:
    """Right answers in the four rounds before the pilot, in percent: \\er + round + question set + model + method."""
    res = root / "experiments" / "results"
    names = {"Isolated-Full": "Full", "Mono-Lattice": "Joint", "LMF-Summary": "Sum", "LMF-BM25": "Bm", "LMF-CLP-NoGate": "Ng", "LMF-CLP": "Ver"}
    lines, leads = [], []
    for rtag, file in (("One", "exp2_stageb_results"), ("Two", "exp2_stageb_amended"), ("Three", "exp2_confirmatory_s20261208"), ("Four", "exp2_overhaul_results")):
        for run in json.loads((res / f"{file}.json").read_text(encoding="utf-8"))["runs"]:
            mtag = "FourB" if "4B-4bit" in run["model_id"] else "NineB"
            for suite, part in (("Sa", run.get("suite_a_5seed", run)), ("Mh", run.get("suite_b_multihop_rag"))):
                if part is None:
                    continue
                acc = {names[a]: v["answerable_acc_pct"] for a, v in part["arms"].items() if a in names}
                lines += [f"\\newcommand{{\\er{rtag}{suite}{mtag}{k}}}{{{_round_half_up_str(v, 1)}}}" for k, v in acc.items()]
                if rtag == "Four":
                    leads += [acc["Joint"] > acc[k] for k in ("Bm", "Ng")]
    # Fourth round: how often the joint summary was ahead of chunks or of spans with the stale filter, and how many of
    # the leads on either side are significant question by question
    lines += [f"\\newcommand{{\\erFourJointAhead}}{{{sum(leads)}}}", f"\\newcommand{{\\erFourPairs}}{{{len(leads)}}}"]
    sig = Counter()
    for run in json.loads((res / "exp2_overhaul_results_rows.json").read_text(encoding="utf-8")):
        for rows in (run["suite_a_rows"], run["multihop_rag_rows"]):
            hit = {a: {r["qid"]: r["correct_allowed"] for r in rows if r["arm"] == a and r["answerable"]} for a in names}
            for a in ("LMF-BM25", "LMF-CLP-NoGate"):
                qids = sorted(hit[a])
                va, vj = [hit[a][q] for q in qids], [hit["Mono-Lattice"][q] for q in qids]
                sig["Joint" if sum(vj) > sum(va) else "Retr"] += _mcnemar_p(va, vj) < 0.05
    lines += [f"\\newcommand{{\\erFourJointSig}}{{{sig['Joint']}}}", f"\\newcommand{{\\erFourRetrSig}}{{{sig['Retr']}}}"]
    # Pilot on news: right answers of 120 with short per-file summaries
    for run in json.loads((res / "exp2_v2_overhaul_results_rows.json").read_text(encoding="utf-8")):
        mtag = "FourB" if "4B-4bit" in run["model_id"] else "NineB"
        n = sum(r["correct_allowed"] for r in run["multihop_rag_rows"] if r["arm"] == "LMF-Summary" and r["answerable"])
        lines.append(f"\\newcommand{{\\vTwoMh{mtag}SumC}}{{{n}}}")
    # Follow-up to the pilot on 4B: summaries as long as the retrieved passages, accuracy in percent
    follow = json.loads((res / "exp2_v2_followup_results.json").read_text(encoding="utf-8"))["runs"][0]
    for tag, part in (("Sa", follow["suite_a_followup_512"]), ("Mh", follow["multihop_followup"])):
        for arm, atag in (("Mono-Lattice-Matched", "Joint"), ("LMF-Summary-Matched", "Sum")):
            lines.append(f"\\newcommand{{\\fu{tag}{atag}}}{{{_round_half_up_str(part[arm]['answerable_acc_pct'], 1)}}}")
    return lines


def _email_macros(root: Path) -> list[str]:
    """Email audiences: \\em + corpus (En, Eu) + variant (none, Hid, Grp) + unit (Thr, Rnd, Fol*, Rec*, Sim*) + metric."""
    d = json.loads((root / "experiments" / "results" / "exp3_email_audience.json").read_text(encoding="utf-8"))
    lines = []

    def add(name: str, value: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    unit_tag = {"thread": "Thr", "thread_random": "Rnd"}
    for k, word in NUM_WORD.items():
        unit_tag |= {f"folder_k{k}": f"Fol{word}", f"recent_k{k}": f"Rec{word}", f"similar_k{k}": f"Sim{word}"}
    unit_tag["similar_k5_closest_quarter"] = "SimClose"
    likeness = d["enron"]["similar_text"].pop("mean_similarity")
    d["enron"]["units"]["main"] |= {f"similar_{unit}": u for unit, u in d["enron"]["similar_text"].items()}
    for key, tag in (("all_groups", "All"), ("closest_quarter", "Close")):
        add(f"emEnSimLike{tag}", _round_half_up_str(likeness[key], 2))
    for corpus, ctag in (("enron", "En"), ("eu_core", "Eu")):
        for variant, vtag in (("main", ""), ("with_hidden_and_lists", "Hid"), ("group_mail", "Grp")):
            for unit, u in d[corpus]["units"].get(variant, {}).items():
                p = f"em{ctag}{vtag}{unit_tag[unit]}"
                for key, mtag in (("owner_only", "OO"), ("retention", "Ret"), ("access_kept", "Kept")):
                    add(f"{p}{mtag}", _pct(u[key]))
                    add(f"{p}{mtag}Lo", _pct(u[f"{key}_ci95"][0]))
                    add(f"{p}{mtag}Hi", _pct(u[f"{key}_ci95"][1]))
                add(f"{p}N", f"{u['n_mailboxes']:,}")
                add(f"{p}Sets", f"{u['n_sets']:,}")
    en, eu = d["enron"], d["eu_core"]
    flow = en["message_flow"]
    for name, value in (
        ("emEnBoxes", en["n_mailboxes_total"]), ("emEnOwners", en["n_mailboxes_with_owner"]),
        ("emEnUnique", flow["unique_in_mailbox"]), ("emEnKept", flow["kept"]), ("emEnHidden", flow["owner_not_listed"]),
        ("emEnListMail", flow["has_list_like_address"]), ("emEnOwnerOnlyMail", flow["only_owner_listed"]),
        ("emEnListLike", en["n_list_like_addresses"]), ("emEnAddresses", en["parse_counts"]["distinct_addresses"]),
        ("emEuBoxes", eu["n_mailboxes_total"]), ("emEuMail", eu["n_messages"]),
    ):
        add(name, f"{value:,}")
    add("emEnOneReader", _pct(en["other_readers_per_message"]["share_equal_to_one"]))
    add("emEnMeanReaders", _round_half_up_str(en["other_readers_per_message"]["mean"], 1))
    add("emEnThrMean", _round_half_up_str(en["messages_per_thread"]["mean"], 1))
    add("emEnThrMedian", f"{en['messages_per_thread']['median']:.0f}")
    add("emEnTwoBoxes", _pct(en["copies_per_message"]["share_in_two_or_more"]))
    # Merging only messages with exactly the same other readers: coverage of the mailbox and days per entry
    for corpus, ctag in ((en, "En"), (eu, "Eu")):
        for key, v in corpus["merge_by_audience"].items():
            p = f"em{ctag}Aud{NUM_WORD[int(key[1:])]}"
            for suf, share in zip(("Cov", "CovLo", "CovHi"), (v["coverage"], *v["coverage_ci95"])):
                add(f"{p}{suf}", _pct(share))
            add(f"{p}N", f"{v['n_mailboxes']:,}")
            add(f"{p}NGroup", f"{v['n_mailboxes_with_a_group']:,}")
            for suf, days in (("Days", v["median_days_same_audience"]), ("DaysRec", v["median_days_recent_mail"])):
                add(f"{p}{suf}", _round_half_up_str(days, 1))
    # Standard errors in points: mailboxes taken as independent, and allowing for the messages they share
    for corpus, unit, tag in ((en, "thread", "EnThr"), (en, "recent_k5", "EnRecFive"), (eu, "recent_k5", "EuRecFive")):
        e, share = corpus["shared_mail_error"][unit], 100 * corpus["units"]["main"][unit]["owner_only"]
        tied = e["mailboxes_sharing_mail_dependent"]
        for suf, v in (("Se", e["mailboxes_independent"]), ("SeTied", tied), ("TiedLo", share - 1.96 * tied), ("TiedHi", share + 1.96 * tied)):
            add(f"em{tag}{suf}", _round_half_up_str(v, 1))
    # How far the shares move when mail with hidden readers or list addresses is put back: the main ones, and all planned ones
    main, hid = en["units"]["main"], en["units"]["with_hidden_and_lists"]
    shift = {u: abs(main[u]["owner_only"] - hid[u]["owner_only"]) for u in hid if u in main}
    add("emEnHidShift", _pct(max(shift[u] for u in ("thread", "folder_k5", "recent_k5"))))
    # Topic folders against consecutive mail in the same mailboxes: the consecutive share, and folder minus consecutive in points
    for k, word in NUM_WORD.items():
        same = en["consecutive_in_folder_mailboxes"][f"k{k}"]
        for key, mtag in (("owner_only", "OO"), ("owner_only_difference", "Diff")):
            for end, value in zip(("", "Lo", "Hi"), (same[key], *same[f"{key}_ci95"])):
                add(f"emEnFolRec{word}{mtag}{end}", _pct(value))
    add("emEnHidShiftAny", _pct(max(shift.values())))
    return lines


def _fixed_k_macros(root: Path) -> list[str]:
    """Pull requests: share of k-file notes only the author could read, as \\cf + repository + All/Two/Three/Five/Ten."""
    d = json.loads((root / "experiments" / "results" / "exp1b_fixed_k.json").read_text(encoding="utf-8"))
    repo_tag = {
        "vllm-project/vllm": "Vllm", "envoyproxy/envoy": "Env", "apache/airflow": "Air",
        "kubernetes/kubernetes": "Kube", "kubernetes-sigs/cluster-api": "Capi", "knative/serving": "Knat",
    }
    unit_tag = {"all_files": "All"} | {f"k{k}": word for k, word in NUM_WORD.items()}
    lines = []
    for repo, units in d["repositories"].items():
        for unit, u in units.items():
            p = f"\\newcommand{{\\cf{repo_tag[repo]}{unit_tag[unit]}"
            for key, mtag in (("author_only", "AO"), ("empty", "NR")):
                vals = (u[key]["pct"], *u[key]["ci95"])
                lines += [f"{p}{mtag}{suf}}}{{{_round_half_up_str(v, 1)}}}" for suf, v in zip(("", "Lo", "Hi"), vals)]
            lines.append(f"{p}N}}{{{u['n_prs']}}}")
    # How alike the rosters inside one pull request are
    for repo, v in d["rosters_within_pr"].items():
        lines += [
            f"\\newcommand{{\\cf{repo_tag[repo]}Same}}{{{_round_half_up_str(v['same_roster_pct'], 1)}}}",
            f"\\newcommand{{\\cf{repo_tag[repo]}Share}}{{{_round_half_up_str(v['different_rosters_sharing_a_person_pct'], 1)}}}",
            f"\\newcommand{{\\cf{repo_tag[repo]}Files}}{{{_round_half_up_str(v['mean_files'], 1)}}}",
            f"\\newcommand{{\\cf{repo_tag[repo]}Rosters}}{{{_round_half_up_str(v['mean_distinct_rosters'], 1)}}}",
        ]
    # Exact 95% upper bound when none of n pull requests loses its readers: whole samples, and the smaller ones at ten files
    def zero_upper(n: int) -> str:
        return _round_half_up_str(100.0 * (1.0 - 0.025 ** (1.0 / n)), 1)

    lines.append(f"\\newcommand{{\\cfZeroUpper}}{{{zero_upper(d['repositories']['knative/serving']['all_files']['n_prs'])}}}")
    at_ten = [u["k10"]["n_prs"] for u in d["repositories"].values() if u["k10"]["author_only"]["pct"] == 0.0]
    lines.append(f"\\newcommand{{\\cfZeroUpperTenLo}}{{{zero_upper(max(at_ten))}}}")
    lines.append(f"\\newcommand{{\\cfZeroUpperTenHi}}{{{zero_upper(min(at_ten))}}}")
    # Kubernetes and its two relatives if a directory's reviewers were not added to those of its parents
    for repo, v in d["only_the_nearest_roster"].items():
        lines.append(f"\\newcommand{{\\cf{repo_tag[repo]}NearAO}}{{{_round_half_up_str(v['author_only']['pct'], 1)}}}")
    # Other readings of the three CODEOWNERS repositories
    reading_tag = {
        "files_without_a_rule_restrict_nobody": "Free", "two_or_more_files_with_a_rule": "Ruled",
        "without_files_only_the_author_reviews": "NoSole", "maintainers_read_every_file": "MaintAll",
    }
    for repo, v in d["sensitivity"].items():
        p = f"\\newcommand{{\\cs{repo_tag[repo]}"
        lines.append(f"{p}Cov}}{{{_round_half_up_str(v['files_with_a_rule_pct'], 1)}}}")
        lines.append(f"{p}NoRule}}{{{_round_half_up_str(100.0 - v['files_with_a_rule_pct'], 1)}}}")
        lines += [f"{p}{tag}}}{{{_round_half_up_str(v[key]['pct'], 1)}}}" for key, tag in reading_tag.items()]
        lines.append(f"{p}RuledN}}{{{v['two_or_more_files_with_a_rule']['n_prs']}}}")
        w = v["different_written_rosters"]
        lines += [f"{p}WrittenShare}}{{{_round_half_up_str(w['sharing_a_person_mean_over_prs_pct'], 1)}}}", f"{p}WrittenN}}{{{w['n_prs']}}}",
                  f"{p}WrittenAll}}{{{_round_half_up_str(w['sharing_a_person_all_pairs_pct'], 1)}}}"]
        if "unlisted_teams" in v:
            t = v["unlisted_teams"]
            lines += [f"{p}LeftOut}}{{{t['files_left_out']}}}", f"{p}LeftOutPrs}}{{{t['prs_with_such_a_file']}}}"]
            for key, tag in (("members_guessed", "Guess"), ("docs_team_is_every_maintainer", "DocsAll"),
                             ("docs_team_is_one_guessed_member", "DocsOne"), ("all_three_are_every_maintainer", "TeamsAll")):
                lines.append(f"{p}{tag}}}{{{_round_half_up_str(t[key]['pct'], 1)}}}")
    return lines


def share_interval(m: dict) -> tuple[float, float]:
    """95% interval of a repository's share. A bootstrap of a zero count has no width, so there we use the exact upper bound."""
    return (0.0, 100 * (1 - 0.025 ** (1 / m["n_prs"]))) if m["n_lost"] == 0 else tuple(m["ci95"])


def _repository_sample_macros(root: Path) -> list[str]:
    """The sample of popular repositories: \\rs + reading + N, Mean, Lo, Hi, Med, QLo, QHi, Zero, Ten, TwentyFive, Fifty."""
    d = json.loads((root / "experiments" / "results" / "exp1c_repository_sample.json").read_text(encoding="utf-8"))
    one = lambda v: _round_half_up_str(v, 1)
    define = lambda name, value: f"\\newcommand{{\\rs{name}}}{{{value}}}"
    tags = {
        "main": "Main", "without_the_two_known_before": "New", "with_files_only_the_author_reviews": "Sole", "only_owners_github_accepts": "Valid",
        "at_least_two_rosters_in_the_file": "TwoRosters", "at_least_ten_people": "TenPeople", "pull_requests_with_several_rosters": "Mixed",
        "retention": "Ret", "k2": "Two", "k3": "Three", "k5": "Five",
    }
    lines = []
    for key, tag in tags.items():
        v = d["summary"][key]
        values = {"Mean": v["mean"], "Lo": v["ci95"][0], "Hi": v["ci95"][1], "Med": v["median"], "QLo": v["quartiles"][0], "QHi": v["quartiles"][1]}
        counts = {"N": v["n_repositories"], "Zero": v["at_zero"], "Ten": v["above_10"], "TwentyFive": v["above_25"], "Fifty": v["above_50"]}
        lines += [define(tag + k, one(x)) for k, x in values.items()] + [define(tag + k, x) for k, x in counts.items()]
    kept = sorted((r for r in d["repositories"] if r["main"]["n_prs"] >= 30), key=lambda r: (-r["main"]["lost_pct"], r["repo"].lower()))
    rest = sorted((r["repo"] for r in d["repositories"] if r["main"]["n_prs"] < 30), key=str.lower)
    steps = d["steps"]
    assert len(kept) == steps["enough_pull_requests"] == d["summary"]["main"]["n_repositories"]
    lines += [
        define("Frame", _grouped(steps["frame"])), define("FewestStars", _grouped(steps["fewest_stars"])), define("Archived", steps["archived"]),
        define("WithFile", steps["with_file"]), define("NoPerson", steps["no_person_named"]), define("Eligible", steps["eligible"]),
        define("TooFew", len(rest)), define("Fetched", _grouped(sum(r["n_prs_examined"] for r in d["repositories"]))),
        define("Usable", _grouped(sum(r["main"]["n_prs"] for r in kept))),
        define("Max", one(kept[0]["main"]["lost_pct"])),
        define("TooFewNames", ", ".join(f"\\texttt{{{r}}}" for r in rest)),
        # One row per repository, largest share first: people named, share of files with known reviewers, pull requests, rosters, result
        define("Rows", " ".join(
            f"\\texttt{{{r['repo']}}} & {_grouped(r['people'])} & {one(r['files_with_known_people_pct'])} & {r['main']['n_prs']} & {one(r['main']['mean_rosters'])} & "
            f"{one(r['main']['lost_pct'])} [{one(share_interval(r['main'])[0])}, {one(share_interval(r['main'])[1])}] \\\\" for r in kept)),
    ]
    share = {r["repo"]: r["main"] for r in kept}
    for repo, tag in (("vllm-project/vllm", "Vllm"), ("apache/airflow", "Air")):  # the two that are also among the six repositories
        lines += [define(tag, one(share[repo]["lost_pct"])), define(tag + "Lo", one(share[repo]["ci95"][0])), define(tag + "Hi", one(share[repo]["ci95"][1]))]
    old = {"vllm-project/vllm": "Vllm", "envoyproxy/envoy": "Env", "apache/airflow": "Air", "kubernetes/kubernetes": "Kube",
           "kubernetes-sigs/cluster-api": "Capi", "knative/serving": "Knat"}
    for r in d["experiment_1_repositories"]:
        lines += [define(f"Old{old[r['repo']]}", one(r["main"]["lost_pct"])), define(f"Old{old[r['repo']]}N", r["main"]["n_prs"])]
    return lines


MAIL_MODELS = (("Qwen3.5-4B", "FourB"), ("Granite-4.2-8B", "Gran"), ("Qwen3.5-9B", "NineB"))
MAIL_STORES = {"full": "Full", "joint": "Joint", "per_message": "Each", "passages": "Pass", "fixed_passages": "Fix", "same_audience": "Same"}
MAIL_TESTS = {"T2": "TTwo", "T3": "TThree", "T4": "TFour"}


def mail_summaries(root: Path, kind: str = "recent") -> dict[str, dict[str, Any]]:
    """Finished runs of the questions about real mail, by model tag. Empty before the experiment has run."""
    paths = {tag: root / "experiments" / "results" / f"exp4_email_qa_{model}_main_{kind}_summary.json" for model, tag in MAIL_MODELS}
    found = {tag: json.loads(path.read_text(encoding="utf-8")) for tag, path in paths.items() if path.exists()}
    if len({(d["setup"]["script_sha256"], d["setup"]["sample_sha256"]) for d in found.values()}) > 1:
        raise SystemExit("The summaries of the mail questions come from different scripts or samples")
    if any(d["questions"] != d["mailboxes"] * d["sets_per_mailbox"] for d in found.values()):
        raise SystemExit("A summary of the mail questions does not cover complete rounds")
    return found


def _mail_question_macros(root: Path) -> list[str]:
    """Questions about real mail: \\mq + model + (Thr for threads) + Own/Col + store + outcome, and TOne to TFour for the planned comparisons."""
    one = lambda v: _round_half_up_str(v, 1)
    lines: list[str] = []

    def signed(v: float) -> str:
        """A difference. One that is not zero but would print as zero gets up to three more decimals, as +0.04: an interval that just
        leaves out zero would otherwise look as if it touched it."""
        if abs(v) < 1e-9:
            return "0.0"
        places = next((n for n in range(1, 5) if float(_round_half_up_str(v, n)) != 0), 1)
        return ("+" if v > 0 else "") + _round_half_up_str(v, places)

    def add(name: str, value: Any) -> None:
        lines.append(f"\\newcommand{{\\mq{name}}}{{{value}}}")

    def spread(name: str, v: dict[str, Any], show: Callable[[float], str] = one) -> None:
        add(name, show(v["mean"]))
        add(name + "Lo", show(v["ci95"][0]))
        add(name + "Hi", show(v["ci95"][1]))

    sample = json.loads((root / "experiments" / "results" / "exp4_email_qa_sample.json").read_text(encoding="utf-8"))
    add("Eligible", sample["mailboxes_with_enough_sets"])
    for key, tag in (("main_recent", ""), ("main_thread", "Thr")):
        s = sample["samples"][key]
        add(tag + "Boxes", s["mailboxes"])
        add(tag + "Sets", f"{s['sets']:,}")
        add(tag + "ColReadsJoint", _pct(s["colleague_may_read_joint_entry"]))
        add(tag + "NoOther", _pct(s["joint_entry_has_no_other_reader"]))
        add(tag + "ColMsgs", one(s["messages_colleague_may_read"]))
        add(tag + "PerSet", one(s["messages_per_set"]))
        add(tag + "ColSent", s["sets_where_the_colleague_sent_the_asked_message"])
    s = sample["samples"]["main_recent"]
    add("SameAlone", s["same_audience_group_size"]["1"])
    add("SameOutside", s["same_audience_entries_with_messages_outside_the_set"])
    add("SameLater", s["same_audience_entries_with_a_message_later_than_the_set"])

    for kind, ktag in (("recent", ""), ("thread", "Thr")):
        found = mail_summaries(root, kind)
        name_of = lambda arm: "None" if arm == "none" else arm.split("/")[0][:3].capitalize() + MAIL_STORES[arm.split("/")[1]]
        for model, d in found.items():
            p = model + ktag
            add(p + "N", f"{d['questions']:,}")
            add(p + "Rounds", d["sets_per_mailbox"])
            add(p + "Ties", sum(d["questions_with_equal_best_scores"].values()))
            for arm, v in d["questions_where_no_passage_fits"].items():
                add(p + name_of(arm).removesuffix("Pass") + "NoFit", v["questions"])
                add(p + name_of(arm).removesuffix("Pass") + "NoFitRight", v["right"])
            for arm, share in d["shares"].items():
                for outcome, tag in (("right", "Right"), ("wrong", "Wrong"), ("declined", "Decl"), ("no entry", "NoEnt")):
                    spread(p + name_of(arm) + tag, share[outcome])
            for store in ("passages", "joint"):  # every mailbox has the same number of questions, so a mean over mailboxes gives back a whole number of answers
                wrong = d["shares"][f"owner/{store}"]["wrong"]["mean"] * d["questions"] / 100
                if abs(wrong - round(wrong)) > 0.01:
                    raise SystemExit(f"{model} {kind}: {wrong} wrong answers of the owner from {store} is no whole number")
                add(f"{p}Own{MAIL_STORES[store]}WrongN", round(wrong))
            for arm, v in d["right_if_forced_to_choose"].items():
                spread(p + name_of(arm) + "Forced", v)
            for arm, v in d["tokens"].items():
                for end, n in (("", v["mean"]), ("Lo", v["ci95"][0]), ("Hi", v["ci95"][1])):
                    add(p + name_of(arm) + "Tok" + end, f"{_round_half_up_int(n):,}")
            for arm, mass in d["mean_probability_on_the_letters"].items():
                add(p + name_of(arm) + "Mass", _pct(mass))
            for note, tag in (("joint", "Joint"), ("each", "Each"), ("same_audience", "Same")):
                if note in d["notes_that_hit_the_limit"]:
                    spread(f"{p}Cut{tag}", d["notes_that_hit_the_limit"][note])
            spread(p + "TOne", d["T1_colleague_passages_minus_joint"], signed)
            for part, tag in (("joint_entry_closed", "Closed"), ("joint_entry_open", "Open")):
                spread(p + "TOne" + tag, d["T1_in_two_parts"][part], signed)
            if shut := d["colleagues_without_a_joint_entry"]:
                add(p + "ShutN", f"{shut['questions']:,}")
                spread(p + "Shut", shut["passages_minus_no_notes"], signed)
                spread(p + "ShutForced", shut["passages_minus_no_notes_if_forced_to_choose"], signed)
            for asker in ("colleague", "owner"):
                v, who = d["passages_with_a_fixed_room"][asker], asker[:3].capitalize()
                spread(f"{p}{who}FixOther", v["other_passages_than_with_the_matched_room"])
                spread(f"{p}{who}FixMatched", v["minus_matched_room"], signed)
                spread(f"{p}{who}FixJoint", v["minus_joint_summary"], signed)
            for test, tag in MAIL_TESTS.items():
                if test in d["tests"]:
                    spread(p + tag, d["tests"][test], signed)
                    add(p + tag + "Abs", one(abs(d["tests"][test]["mean"])))
                    add(p + tag + "PHolm", _fmt_p(d["tests"][test]["p_holm"]))
                    add(p + tag + "Star", "$^{*}$" if d["tests"][test]["p_holm"] < 0.05 else "")
            # Split by the messages a colleague may read, by the place of the asked message, and by the size of the same-audience entry
            for key, tag in (("colleague_right_by_messages_readable", "Read"), ("owner_right_by_position_of_the_message", "Pos")):
                for n, v in d[key].items():
                    if kind == "recent":
                        place = ("One", "Two", "Three", "Four", "Five")[int(n) - (tag == "Read")]
                        for store, stag in MAIL_STORES.items():
                            for end, x in (("", v[store]["mean"]), ("Lo", v[store]["ci95"][0]), ("Hi", v[store]["ci95"][1])):
                                add(f"{p}{tag}{place}{stag}{end}", _round_half_up_int(x))
                        add(f"{p}{tag}{place}N", v["questions"])
            for size, tag in (("one", "SizeOne"), ("two_to_four", "SizeMid"), ("five", "SizeFive")):
                if size in d["T4_by_messages_behind_the_entry"]:
                    v = d["T4_by_messages_behind_the_entry"][size]
                    spread(p + tag, v, signed)
                    add(p + tag + "N", v["questions"])
            # The same differences where no summary in the comparison reached its limit (Free) and where one did (Hit). A group can be empty
            for test, parts in d["tests_by_whether_a_compared_summary_hit_its_limit"].items():
                name, v = p + "Free" + MAIL_TESTS[test], parts.get("no")
                add(name + "N", f"{v['questions']:,}" if v else 0)
                add(name + "Boxes", v["mailboxes"] if v else 0)
                if v:
                    spread(name, v["difference"], signed)
                for end in () if v else ("", "Lo", "Hi"):
                    add(name + end, "\\text{n/a}")
                if hit := parts.get("yes"):
                    add(f"{p}Hit{MAIL_TESTS[test]}N", f"{hit['questions']:,}")
                    spread(f"{p}Hit{MAIL_TESTS[test]}", hit["difference"], signed)
        # Smallest and largest share over the models, for sentences about all of them
        if found:
            def extremes(name: str, values: list[float]) -> None:
                add(f"{ktag}Min{name}", one(min(values)))
                add(f"{ktag}Max{name}", one(max(values)))

            add(ktag + "Models", len(found))
            add(ktag + "FixedRoom", next(iter(found.values()))["passages_with_a_fixed_room"]["tokens"])
            for test, tag in MAIL_TESTS.items():  # smallest and largest difference, without the sign, if all models moved the same way
                means = [d["tests"][test]["mean"] for d in found.values() if test in d["tests"]]
                if means and (min(means) > 0 or max(means) < 0):
                    extremes(tag + "Abs", [abs(m) for m in means])
            for arm in next(iter(found.values()))["shares"]:
                for outcome, tag in (("right", "Right"), ("wrong", "Wrong"), ("declined", "Decl")):
                    extremes(name_of(arm) + tag, [d["shares"][arm][outcome]["mean"] for d in found.values()])
            for arm in next(iter(found.values()))["right_if_forced_to_choose"]:
                extremes(name_of(arm) + "Forced", [d["right_if_forced_to_choose"][arm]["mean"] for d in found.values()])
            add(ktag + "MaxOwnWrongN", max(round(d["shares"][f"owner/{store}"]["wrong"]["mean"] * d["questions"] / 100)
                                           for d in found.values() for store in ("passages", "joint")))
    return lines


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    exp1 = json.loads((root / "experiments" / "results" / "exp1_codeowners_results.json").read_text(encoding="utf-8"))
    exp3 = json.loads((root / "experiments" / "results" / "exp2_v3_h100_bf16_results.json").read_text(encoding="utf-8"))
    rows3 = json.loads((root / "experiments" / "results" / "exp2_v3_h100_bf16_results_rows.json").read_text(encoding="utf-8"))
    rows3_by_m = {r["model_id"]: r for r in rows3}
    # Repositories with a CODEOWNERS file are replayed in exp1b, which has the fixed rule matcher and leaves out files of
    # envoy teams with no public member list
    exp1b = json.loads((root / "experiments" / "results" / "exp1b_fixed_k.json").read_text(encoding="utf-8"))
    redone = {(r["repo"], r["mode"]): r for runs in exp1b["whole_requests"].values() for r in runs}
    exp1["repositories"] = [redone.get((r["repo"], r["mode"]), r) for r in exp1["repositories"]]
    out_path = root / "paper" / "v3_metrics.tex"

    lines = ["% Auto-generated from primary JSON artifacts (Exp1 + Exp2 v3 H100 bf16) -- DO NOT EDIT BY HAND"]

    # Source line counts & test count
    core_files = ("acl.py", "store.py", "bm25.py", "ledger.py", "verify.py", "mlx_engine.py")
    core_lines = sum(len((root / "src" / "lmf_clp" / f).read_text(encoding="utf-8").splitlines()) for f in core_files)
    all_src_lines = sum(len(p.read_text(encoding="utf-8").splitlines()) for p in (root / "src" / "lmf_clp").glob("*.py"))
    lines.append(f"\\newcommand{{\\srcCoreLines}}{{{core_lines:,}}}")
    lines.append(f"\\newcommand{{\\srcAllLines}}{{{all_src_lines:,}}}")

    # Exp1 repository macros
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
    # Recompute exact single-rounded native Mono@3 and evaluated-file explicit coverage from raw PR traces
    exact_native_mono3: dict[tuple[str, str], float] = {}
    exact_eval_cov: dict[tuple[str, str], float] = {}
    raw_prs_p = root / "experiments" / "data" / "real_codeowners_prs.json"
    if raw_prs_p.exists():
        import sys as _sys
        _sys.path.insert(0, str(root / "experiments"))
        import exp1_codeowners_trace as _e1
        import exp1b_fixed_k_replay as _e1b
        for spec in map(_e1b.listed_members_only, json.loads(raw_prs_p.read_text(encoding="utf-8"))):
            repo = spec["repo"]
            is_co = spec["kind"] == "github_codeowners"
            mode = "github_codeowners_native" if is_co else "prow_owners_inherited"
            acl, _, _ = _e1.build_acl_for_repo(
                spec, inherit_parents=(not is_co), codeowners_mode="native_last_match"
            )
            all_u = acl.users()
            eval_files: set[str] = set()
            narrow_slots = 0
            tot_slots = 0
            for pr in spec["prs"]:
                ft = tuple(pr["files"][:15])
                if len(ft) < 2:
                    continue
                eval_files.update(ft)
                meet = set.intersection(*(set(acl.audience(d, all_u)) for d in ft))
                tot_slots += len(ft)
                if len(meet) <= 3:
                    narrow_slots += len(ft)
            exact_native_mono3[(repo, mode)] = 100.0 * narrow_slots / max(1, tot_slots)
            if is_co:
                exact_eval_cov[(repo, mode)] = 100.0 * len(eval_files & _e1b.deciding_rules(spec).keys()) / max(1, len(eval_files))
            else:
                exact_eval_cov[(repo, mode)] = 100.0

    for r in exp1["repositories"]:
        tag = repo_tags.get((r["repo"], r["mode"]))
        if not tag:
            continue
        p = f"\\newcommand{{\\rp{tag}"
        cdf_m = r["cdf_mono_weighted_pct"]
        lines.append(f"{p}Oid}}{{{r['head_oid']}}}")
        lines.append(f"{p}EvalFiles}}{{{r['evaluated_distinct_files']}}}")
        lines.append(f"{p}RawFiles}}{{{r['raw_distinct_files']}}}")
        lines.append(f"{p}ExpCov}}{{{r.get('explicit_rule_file_cov_pct', 100.0):.1f}}}")
        eval_cov = exact_eval_cov.get((r["repo"], r["mode"]), r.get("explicit_rule_file_cov_pct", 100.0))
        lines.append(f"{p}EvalCov}}{{{eval_cov:.1f}}}")
        lines.append(f"{p}RMin}}{{{r.get('rmin_retention_weighted_pct', 100.0):.1f}}}")
        # Single-rounded half-up mean_k from exact total_arity_units / multi_file_prs (e.g. 657/120 = 5.475 -> 5.48)
        raw_mk = r["total_arity_units"] / max(1, r["multi_file_prs"])
        lines.append(f"{p}MeanK}}{{{_round_half_up_str(raw_mk, 2)}}}")
        lines.append(f"{p}RhoStarPct}}{{{100.0 * r.get('rho_breakeven', 0.0):.1f}}}")
        lines.append(f"{p}MedDoc}}{{{int(r['median_doc_audience'])}}}")
        lines.append(f"{p}MedMeet}}{{{int(r['median_meet_audience'])}}}")
        lines.append(f"{p}EmptyMeet}}{{{r['empty_meet_pr_pct']:.1f}}}")
        lines.append(f"{p}EmptyW}}{{{r.get('empty_meet_weighted_pct', 0.0):.1f}}}")
        mono_w = exact_native_mono3.get((r["repo"], r["mode"]), r["mono_narrow_weighted_pct"])
        if (r["repo"], r["mode"]) in exact_native_mono3:
            cdf3 = float(cdf_m.get("3", mono_w))
            cdf5 = float(cdf_m.get("5", mono_w))
            assert abs(mono_w - cdf3) <= 0.06, (
                f"Native Mono@3 mismatch for {r['repo']} ({r['mode']}): "
                f"recomputed {mono_w:.4f}% vs JSON cdf_mono_weighted_pct['3']={cdf3:.4f}%"
            )
            assert mono_w <= cdf5 + 0.06, (
                f"Monotonicity violation for {r['repo']} ({r['mode']}): "
                f"Mono@3={mono_w:.4f}% > Mono@5={cdf5:.4f}%"
            )
        lines.append(f"{p}MonoW}}{{{mono_w:.1f}}}")
        lines.append(f"{p}MOne}}{{{r['doc_floor_m1_weighted_pct']:.1f}}}")
        lines.append(f"{p}AuthInMeet}}{{{r.get('author_in_meet_pr_pct', 0.0):.1f}}}")
        lines.append(f"{p}RevInMeet}}{{{r.get('reviewer_in_meet_pr_pct', 0.0):.1f}}}")
        lines.append(f"{p}Bots}}{{{r.get('automation_prs', 0)}}}")
        lines.append(f"{p}HumEmpty}}{{{r.get('human_only_empty_meet_pr_pct', 0.0):.1f}}}")
        lines.append(f"{p}HumRMin}}{{{r.get('human_only_rmin_weighted_pct', 0.0):.1f}}}")
        lines.append(f"{p}CdfFour}}{{{cdf_m.get('4', 0.0):.1f}}}")
        lines.append(f"{p}CdfFive}}{{{cdf_m.get('5', 0.0):.1f}}}")
        lines.append(f"{p}CdfEight}}{{{cdf_m.get('8', 0.0):.1f}}}")
        lines.append(f"{p}CdfTen}}{{{cdf_m.get('10', 0.0):.1f}}}")
        if r.get("pr_date_min") and r.get("pr_date_max"):
            lines.append(f"{p}DateMin}}{{{r['pr_date_min']}}}")
            lines.append(f"{p}DateMax}}{{{r['pr_date_max']}}}")

    native_repos = [r for r in exp1["repositories"] if r["mode"] in ("github_codeowners_native", "prow_owners_inherited")]
    max_bot_rmin = max(abs(r["rmin_retention_weighted_pct"] - r["human_only_rmin_weighted_pct"]) for r in native_repos)
    lines.append(f"\\newcommand{{\\rpMaxBotDeltaRMin}}{{{max_bot_rmin:.1f}}}")

    k8 = exp1["k8s_inheritance_audit"]
    stops = dict(k8["top_stop_points"])
    lines.append(f"\\newcommand{{\\kEightTotalSlots}}{{{k8['total_file_slots']}}}")
    lines.append(f"\\newcommand{{\\kEightRootSlots}}{{{k8['root_reach_slots']}}}")
    lines.append(f"\\newcommand{{\\kEightRootPct}}{{{k8['root_reach_pct']:.1f}}}")
    lines.append(f"\\newcommand{{\\kEightPkgStops}}{{{stops.get('pkg/OWNERS', 0)}}}")
    lines.append(f"\\newcommand{{\\kEightStgStops}}{{{stops.get('staging/OWNERS', 0)}}}")
    lines.append(f"\\newcommand{{\\kEightTestStops}}{{{stops.get('test/OWNERS', 0)}}}")
    lines.append(f"\\newcommand{{\\kEightEmptyRootUnchanged}}{{{k8['empty_root_unchanged_prs']}}}")
    lines.append(f"\\newcommand{{\\kEightEmptyRootChanged}}{{{k8['empty_root_changed_due_to_unowned_file_prs']}}}")
    lines.append(f"\\newcommand{{\\kEightCommonSubtree}}{{{k8['common_approvers_across_top_subtrees']}}}")

    rt = exp1["microbenchmarks"]["refusal_timing_3000_probes"]
    lines.append(f"\\newcommand{{\\rtHotUs}}{{{rt['hot_cached']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtColdUs}}{{{rt['cold_uncached']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtMissUs}}{{{rt['missing_doc']['mean_us']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdDiffNs}}{{{rt['hot_vs_cold']['diff_ns']:.1f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdT}}{{{rt['hot_vs_cold']['welch_t']:.2f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdP}}{{{rt['hot_vs_cold']['p_value']:.3f}}}")
    lines.append(f"\\newcommand{{\\rtHotColdMI}}{{{rt['hot_vs_cold']['mi_bits']:.4f}}}")
    lines.append(f"\\newcommand{{\\rtMissDiffNs}}{{{abs(rt['missing_vs_cold']['diff_ns']):.1f}}}")
    miss_p = float(rt["missing_vs_cold"]["p_value"])
    lines.append(f"\\newcommand{{\\rtMissP}}{{{_fmt_p(miss_p)}}}")

    ch = exp1["microbenchmarks"]["org_10k_churn"]
    ch_ent = int(ch["scoped_pair_epoch"]["still_entitled"])
    ch_ren = int(ch["scoped_pair_epoch"]["o1_renewals"])
    lines.append(f"\\newcommand{{\\chGlobalPct}}{{{ch['global_epoch']['o1_renewal_pct']:.1f}}}")
    lines.append(f"\\newcommand{{\\chScopedPct}}{{{100.0 * ch_ren / max(1, ch_ent):.1f}}}")
    lines.append(f"\\newcommand{{\\chScopedEntitled}}{{{ch_ent}}}")
    lines.append(f"\\newcommand{{\\chScopedRenewals}}{{{ch_ren}}}")

    # Exp2 v3 (H100 bf16, 11 arms) macros
    lines.append(f"\\newcommand{{\\vThreeElapsedMin}}{{{exp3.get('elapsed_total_seconds', 0.0) / 60.0:.1f}}}")
    model_tags = {"Qwen/Qwen3.5-4B": "FourB", "Qwen/Qwen3.5-9B": "NineB"}
    arm_tags = {
        "No-Context": "NoCtx",
        "No-Context-AllowAbstain": "NoCtxAb",
        "Isolated-Full": "Full",
        "Isolated-Full+Gate": "FullG",
        "Mono-Lattice": "Mono",
        "LMF-Summary": "Sum",
        "LMF-BM25": "Bm",
        "LMF-BM25-NoOverlap": "BmNo",
        "LMF-CLP-NoSup": "ClpNs",
        "LMF-CLP-NoGate": "ClpNg",
        "LMF-CLP": "Clp",
    }

    for run in exp3["runs"]:
        mid = run["model_id"]
        mtag = model_tags[mid]
        lines.append(f"\\newcommand{{\\sha{mtag}}}{{{run['commit_sha'][:8]}}}")
        lines.append(f"\\newcommand{{\\elapsed{mtag}Min}}{{{run['elapsed_seconds'] / 60.0:.1f}}}")

        mhm = run["multihop_rag_meta"]
        lines.append(f"\\newcommand{{\\mhDocCount}}{{{mhm['selected_articles']}}}")
        lines.append(f"\\newcommand{{\\mhUniqueTuples}}{{{mhm['unique_tuples']}}}")
        lines.append(f"\\newcommand{{\\mhQualPool}}{{{_grouped(mhm['qualifying_answerable_pool'])}}}")
        lines.append(f"\\newcommand{{\\mhMaxArtFreq}}{{{mhm['max_observed_article_freq_ans']}}}")
        lines.append(f"\\newcommand{{\\mhAlwaysYes}}{{{mhm['always_yes_acc_pct']:.1f}}}")

        sup = run["supersession_audit"]
        lines.append(f"\\newcommand{{\\sup{mtag}PmTotal}}{{{sup['suite_a_postmortems_total']}}}")
        lines.append(f"\\newcommand{{\\sup{mtag}PmExact}}{{{sup['suite_a_exact_p2p4_to_p6']}}}")
        lines.append(f"\\newcommand{{\\sup{mtag}PmEmptyAct}}{{{sup['suite_a_empty_active']}}}")
        lines.append(f"\\newcommand{{\\sup{mtag}MhTotal}}{{{sup['multihop_articles_total']}}}")
        lines.append(f"\\newcommand{{\\sup{mtag}MhFlagged}}{{{sup['multihop_articles_flagged_superseded']}}}")

        m_rows = rows3_by_m[mid]
        for skey, stag, rkey in (
            ("suite_a_v3", "Sa", "suite_a_rows"),
            ("suite_b_multihop_v3", "Mh", "multihop_rag_rows"),
        ):
            sdata = run[skey]
            by_arm: dict[str, list[dict[str, Any]]] = {}
            for r in m_rows[rkey]:
                by_arm.setdefault(r["arm"], []).append(r)

            for aname, atag in arm_tags.items():
                rec = sdata["arms"][aname]
                p = f"\\newcommand{{\\{stag}{mtag}{atag}"
                lo, hi = rec["answerable_ci95"]
                lines.append(f"{p}Acc}}{{{rec['answerable_acc_pct']:.1f}}}")
                lines.append(f"{p}CiLo}}{{{lo:.1f}}}")
                lines.append(f"{p}CiHi}}{{{hi:.1f}}}")
                lines.append(f"{p}PrecAns}}{{{rec['precision_answered_ans_pct']:.1f}}}")
                lines.append(f"{p}UnansAbst}}{{{rec['unanswerable_abstention_pct']:.1f}}}")
                lines.append(f"{p}Cov}}{{{rec['coverage_allowed_pct']:.1f}}}")
                lines.append(f"{p}CapA}}{{{rec['hit_cap_allowed_count']}}}")
                lines.append(f"{p}CapF}}{{{rec['hit_cap_forced_count']}}}")
                lines.append(f"{p}StaleF}}{{{rec['stale_final_allowed']}}}")
                lines.append(f"{p}StaleA}}{{{rec['stale_anywhere_allowed']}}}")
                lines.append(f"{p}ErrA}}{{{rec['unlabelled_errors_allowed']}}}")
                lines.append(f"{p}ErrF}}{{{rec['unlabelled_errors_forced']}}}")
                lines.append(f"{p}ErrFAns}}{{{rec['unlabelled_errors_forced_ans_only']}}}")
                lines.append(f"{p}LabF}}{{{rec['labelled_guesses_forced']}}}")
                lines.append(f"{p}LabFAns}}{{{rec['labelled_guesses_forced_ans_only']}}}")
                lines.append(f"{p}UnansCertF}}{{{rec['unans_certified_forced_count']}}}")
                lines.append(f"{p}FlagCorrF}}{{{rec['ans_flagged_but_correct_forced']}}}")
                lines.append(f"{p}CtxC}}{{{_grouped(rec['avg_context_chars'])}}}")
                lines.append(f"{p}IngK}}{{{rec['ingest_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}QTokK}}{{{rec['query_tokens'] / 1000.0:.1f}}}")
                lines.append(f"{p}TotK}}{{{_grouped(rec['total_tokens'] / 1000.0, 1)}}}")
                lines.append(f"{p}QTokR}}{{{rec['query_token_ratio']:.2f}}}")
                lines.append(f"{p}TokR}}{{{rec['token_ratio']:.2f}}}")
                lines.append(f"{p}WallS}}{{{rec['wall_seconds']:.1f}}}")
                for cat_k, cat_v in rec["by_category"].items():
                    ctag = "".join(w.title() for w in cat_k.split("_")).replace("2", "Two").replace("3", "Three")
                    lines.append(f"{p}Cat{ctag}}}{{{cat_v['acc_pct']:.1f}}}")
                if aname == "LMF-CLP":
                    lines.append(f"{p}IsoIngK}}{{{rec['isolated_clp_ingest_tokens'] / 1000.0:.1f}}}")
                    lines.append(f"{p}IngSpeedupX}}{{{rec['ingest_sharing_speedup_x']:.1f}}}")

                arows = by_arm[aname]
                ans_r = [r for r in arows if r["answerable"]]
                unans_r = [r for r in arows if not r["answerable"]]
                ans_c_cnt = sum(1 for r in ans_r if r["correct_allowed"])
                unans_a_cnt = sum(1 for r in unans_r if r["abstained_allowed"])
                lines.append(f"{p}AnsCorrCnt}}{{{ans_c_cnt}}}")
                lines.append(f"{p}AnsAbstCnt}}{{{sum(1 for r in ans_r if r['abstained_allowed'])}}}")
                lines.append(f"{p}AnsWrongCnt}}{{{sum(1 for r in ans_r if (not r['abstained_allowed']) and (not r['correct_allowed']))}}}")
                lines.append(f"{p}JointAcc}}{{{100.0 * (ans_c_cnt + unans_a_cnt) / max(1, len(arows)):.1f}}}")

                gfin = rec.get("gate_final_reasons_ans", {})
                if gfin:
                    named_keys = (
                        ("verified", "GVer"),
                        ("verified_abstention", "GAbst"),
                        ("quote_not_verbatim_in_span", "GNonVerb"),
                        ("invalid_or_unquoted_expr", "GInvExpr"),
                        ("boolean_expr_contradicts_answer", "GBoolCon"),
                        ("no_citations", "GNoCit"),
                    )
                    nsum = 0
                    for gk, gsuf in named_keys:
                        val = int(gfin.get(gk, 0))
                        nsum += val
                        lines.append(f"{p}{gsuf}}}{{{val}}}")
                    lines.append(f"{p}GOther}}{{{int(sum(gfin.values()) - nsum)}}}")

            # Exact paired differences vs Mono-Lattice directly from raw counts (no double rounding!)
            mono_c = sum(1 for r in by_arm["Mono-Lattice"] if r["answerable"] and r["correct_allowed"])
            n_ans_s = sum(1 for r in by_arm["Mono-Lattice"] if r["answerable"])
            for an, suf in (("LMF-CLP-NoSup", "Ns"), ("LMF-BM25-NoOverlap", "BmNo"), ("LMF-BM25", "Bm"), ("LMF-Summary", "Sum"), ("LMF-CLP-NoGate", "Ng")):
                an_c = sum(1 for r in by_arm[an] if r["answerable"] and r["correct_allowed"])
                diff = 100.0 * (an_c - mono_c) / max(1, n_ans_s)
                lines.append(f"\\newcommand{{\\{stag}{mtag}Diff{suf}Mono}}{{{diff:+.1f}}}")

            # Holm & raw p-values for the configured 13-contrast v3 family
            ph, pr = sdata["p_holm"], sdata["p_raw"]
            p_map = {
                "PAccNgNs": "acc_clpng_vs_nosup",
                "PAccNsBmNo": "acc_nosup_vs_bm25no",
                "PAccBmNoBm": "acc_bm25no_vs_bm25",
                "PAccNgBm": "acc_clpng_vs_bm25",
                "PAccNgMono": "acc_clpng_vs_mono",
                "PAccNsMono": "acc_nosup_vs_mono",
                "PAccBmNoMono": "acc_bm25no_vs_mono",
                "PAccSumMono": "acc_sum_vs_mono",
                "PAccNgFull": "acc_clpng_vs_full",
                "PFerrClpNg": "ferr_clp_vs_nogate",
                "PFerrFullG": "ferr_fullgate_vs_full",
                "PFerrAnsClpNg": "ferr_ans_clp_vs_nogate",
                "PFerrAnsFullG": "ferr_ans_fullgate_vs_full",
            }
            for msuf, pk in p_map.items():
                if pk in ph:
                    lines.append(f"\\newcommand{{\\{stag}{mtag}{msuf}}}{{{_fmt_p(ph[pk])}}}")
                if pk in pr:
                    lines.append(f"\\newcommand{{\\{stag}{mtag}Raw{msuf}}}{{{_fmt_p(pr[pk])}}}")

            # Recompute template-clustered Wilcoxon tests on integer hit differences (zero_method='wilcox')
            # to avoid IEEE-754 tie-splitting when subtracting floating-point per-template proportions.
            if skey == "suite_a_v3":
                tpl_pairs = (
                    ("clpng_vs_nosup", "NgNs", "LMF-CLP-NoGate", "LMF-CLP-NoSup"),
                    ("nosup_vs_bm25no", "NsBmNo", "LMF-CLP-NoSup", "LMF-BM25-NoOverlap"),
                    ("bm25no_vs_bm25", "BmNoBm", "LMF-BM25-NoOverlap", "LMF-BM25"),
                    ("clpng_vs_mono", "NgMono", "LMF-CLP-NoGate", "Mono-Lattice"),
                    ("nosup_vs_mono", "NsMono", "LMF-CLP-NoSup", "Mono-Lattice"),
                    ("bm25no_vs_mono", "BmNoMono", "LMF-BM25-NoOverlap", "Mono-Lattice"),
                    ("sum_vs_mono", "SumMono", "LMF-Summary", "Mono-Lattice"),
                    ("clpng_vs_full", "NgFull", "LMF-CLP-NoGate", "Isolated-Full"),
                )
                tpl_raw: dict[str, float] = {}
                tpl_rec: dict[str, tuple[str, int, int, int, float]] = {}
                for tk, tsuf, a1, a2 in tpl_pairs:
                    m1: dict[str, int] = defaultdict(int)
                    m2: dict[str, int] = defaultdict(int)
                    for r in by_arm[a1]:
                        if r["answerable"]:
                            m1[r["template_id"]] += int(bool(r["correct_allowed"]))
                    for r in by_arm[a2]:
                        if r["answerable"]:
                            m2[r["template_id"]] += int(bool(r["correct_allowed"]))
                    tids = sorted(set(m1) | set(m2))
                    diffs = [m1[t] - m2[t] for t in tids]
                    w = sum(1 for d in diffs if d > 0)
                    l = sum(1 for d in diffs if d < 0)
                    ti = len(diffs) - w - l
                    nz = [d for d in diffs if d != 0]
                    pw = float(sp_stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided").pvalue) if nz else 1.0
                    tpl_raw[tk] = pw
                    tpl_rec[tk] = (tsuf, w, l, ti, pw)
                tpl_holm = _holm(tpl_raw)
                for tk, (tsuf, w, l, ti, pw) in tpl_rec.items():
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplW{tsuf}}}{{{w}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplL{tsuf}}}{{{l}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplT{tsuf}}}{{{ti}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplP{tsuf}}}{{{_fmt_p(tpl_holm[tk])}}}")
                    lines.append(f"\\newcommand{{\\{stag}{mtag}TplRawP{tsuf}}}{{{_fmt_p(pw)}}}")

            if skey == "suite_b_multihop_v3":
                n_q = sdata["arms"]["Mono-Lattice"]["n_total"]
                n_tup = mhm["unique_tuples"]
                mono_r = sdata["arms"]["Mono-Lattice"]
                lines.append(f"\\newcommand{{\\Mh{mtag}MonoIngPerTup}}{{{mono_r['ingest_tokens'] / n_tup:,.0f}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}MonoQPer}}{{{mono_r['query_tokens'] / n_q:,.0f}}}")
                for cname, csuf in (("LMF-BM25-NoOverlap", "BmNo"), ("LMF-CLP-NoSup", "ClpNs"), ("LMF-Summary", "Sum")):
                    lines.append(f"\\newcommand{{\\Mh{mtag}{csuf}QPer}}{{{sdata['arms'][cname]['query_tokens'] / n_q:,.0f}}}")
                nc_ok = {r["qid"] for r in by_arm["No-Context"] if r["answerable"] and r["correct_allowed"]}
                ovs, lost_absts, lost_wrongs = [], [], []
                for ra in ("LMF-BM25", "LMF-BM25-NoOverlap", "LMF-CLP-NoSup", "LMF-CLP-NoGate"):
                    ra_ans = [r for r in by_arm[ra] if r["answerable"] and r["qid"] in nc_ok]
                    if ra in RETRIEVAL_ARMS.values():
                        kept = Counter(_outcome(r) for r in ra_ans)
                        rtag = next(k for k, v in RETRIEVAL_ARMS.items() if v == ra)
                        lines.append(f"\\newcommand{{\\Mh{mtag}Known{rtag}D}}{{{kept['declined']}}}")
                        lines.append(f"\\newcommand{{\\Mh{mtag}Known{rtag}W}}{{{kept['wrong']}}}")
                    ovs.append(sum(1 for r in ra_ans if r["correct_allowed"]))
                    lost_absts.append(sum(1 for r in ra_ans if r["abstained_allowed"]))
                    lost_wrongs.append(sum(1 for r in ra_ans if (not r["correct_allowed"]) and (not r["abstained_allowed"])))
                lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxOverlapMin}}{{{min(ovs)}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxOverlapMax}}{{{max(ovs)}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxLostAbstMin}}{{{min(lost_absts)}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxLostAbstMax}}{{{max(lost_absts)}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxLostWrongMin}}{{{min(lost_wrongs)}}}")
                lines.append(f"\\newcommand{{\\Mh{mtag}NoCtxLostWrongMax}}{{{max(lost_wrongs)}}}")
                full_c = sum(1 for r in by_arm["Isolated-Full"] if r["answerable"] and r["correct_allowed"])
                ns_c = sum(1 for r in by_arm["LMF-CLP-NoSup"] if r["answerable"] and r["correct_allowed"])
                full_ns_diff = 100.0 * (full_c - ns_c) / max(1, n_ans_s)
                lines.append(f"\\newcommand{{\\Mh{mtag}DiffFullNs}}{{{full_ns_diff:+.1f}}}")
                # Clean 9-test accuracy-only Holm on MultiHop-RAG (excluding 4 copied allowed-mode error slots)
                acc9_raw = {k: v for k, v in pr.items() if k.startswith("acc_")}
                acc9_holm = _holm(acc9_raw)
                for msuf, pk in (("BmNoMono", "acc_bm25no_vs_mono"), ("NsMono", "acc_nosup_vs_mono"), ("NgMono", "acc_clpng_vs_mono")):
                    lines.append(f"\\newcommand{{\\Mh{mtag}HolmNine{msuf}}}{{{_fmt_p(acc9_holm[pk])}}}")
            elif skey == "suite_a_v3":
                full_c = sum(1 for r in by_arm["Isolated-Full"] if r["answerable"] and r["correct_allowed"])
                ns_c = sum(1 for r in by_arm["LMF-CLP-NoSup"] if r["answerable"] and r["correct_allowed"])
                full_ns_diff = 100.0 * (full_c - ns_c) / max(1, n_ans_s)
                lines.append(f"\\newcommand{{\\Sa{mtag}DiffFullNs}}{{{full_ns_diff:+.1f}}}")
                # Uncapped answerable forced errors for Isolated-Full vs Isolated-Full+Gate at cap 512
                rf3 = {r["qid"]: r for r in by_arm["Isolated-Full"] if r["answerable"]}
                rg3 = {r["qid"]: r for r in by_arm["Isolated-Full+Gate"] if r["answerable"]}
                q3s = sorted(set(rf3) & set(rg3))
                u3 = [q for q in q3s if (not rf3[q]["hit_cap_forced"]) and (not rg3[q]["hit_cap_forced"])]
                u3_f = sum(1 for q in u3 if rf3[q]["unlabelled_err_forced"])
                u3_g = sum(1 for q in u3 if rg3[q]["unlabelled_err_forced"])
                p_u3 = _mcnemar_p([not rf3[q]["unlabelled_err_forced"] for q in u3], [not rg3[q]["unlabelled_err_forced"] for q in u3])
                lines.append(f"\\newcommand{{\\Sa{mtag}UncapFullErrFAns}}{{{u3_f}}}")
                lines.append(f"\\newcommand{{\\Sa{mtag}UncapFullGErrFAns}}{{{u3_g}}}")
                lines.append(f"\\newcommand{{\\Sa{mtag}UncapFullErrP}}{{{_fmt_p(p_u3)}}}")

                # Forced-null refusal sensitivity analysis (distinguishing literal denials from concrete fabrications)
                re_not_ment = re.compile(r"not mentioned(?: in (?:the )?(?:provided )?(?:context|text))?\.?", re.I)
                re_short4 = re.compile(r"not (?:mentioned|found|configured|specified)(?: in (?:the )?(?:provided )?(?:context|text))?\.?", re.I)
                re_long_den = re.compile(r"the provided (?:items|documents) do not contain information about\b", re.I)
                plain_ctx_arms = (
                    "Isolated-Full", "Mono-Lattice", "LMF-Summary",
                    "LMF-BM25", "LMF-BM25-NoOverlap", "LMF-CLP-NoSup", "LMF-CLP-NoGate",
                )
                plain_tot_null = 0
                plain_nm_null = 0
                plain_s4_null = 0
                for pa in plain_ctx_arms:
                    for r in by_arm[pa]:
                        if (not r["answerable"]) and r["unlabelled_err_forced"]:
                            plain_tot_null += 1
                            fin = _extract_plain_final(r["pred_forced"])
                            if re_not_ment.fullmatch(fin):
                                plain_nm_null += 1
                            if re_short4.fullmatch(fin):
                                plain_s4_null += 1
                lines.append(f"\\newcommand{{\\Sa{mtag}NullPlainTot}}{{{plain_tot_null}}}")
                lines.append(f"\\newcommand{{\\Sa{mtag}NullPlainNm}}{{{plain_nm_null}}}")
                lines.append(f"\\newcommand{{\\Sa{mtag}NullPlainSFour}}{{{plain_s4_null}}}")

                # Concrete fabricated vs explicit denial breakdown among certified 9B/4B gated forced nulls
                for ga, gtag in (("Isolated-Full+Gate", "FullG"), ("LMF-CLP", "Clp")):
                    cert_rows = [r for r in by_arm[ga] if (not r["answerable"]) and r["certified_forced"]]
                    den_cnt = sum(
                        1 for r in cert_rows
                        if re_short4.fullmatch(_extract_plain_final(r["pred_forced"]))
                        or re_long_den.match(_extract_plain_final(r["pred_forced"]))
                    )
                    lines.append(f"\\newcommand{{\\Sa{mtag}{gtag}UnansDenF}}{{{den_cnt}}}")
                    lines.append(f"\\newcommand{{\\Sa{mtag}{gtag}UnansConcF}}{{{len(cert_rows) - den_cnt}}}")

                # Re-run full 13-test Holm family under narrow "not mentioned", 4-form, and 4-form+long-denial rules
                for tier_tag, tier_fn in (
                    ("Nm", lambda fin: bool(re_not_ment.fullmatch(fin))),
                    ("SFour", lambda fin: bool(re_short4.fullmatch(fin))),
                    ("Long", lambda fin: bool(re_short4.fullmatch(fin) or re_long_den.match(fin))),
                ):
                    p_tier = dict(pr)
                    for a_arm, b_arm, pk, psuf in (
                        ("Isolated-Full", "Isolated-Full+Gate", "ferr_fullgate_vs_full", "FullG"),
                        ("LMF-CLP-NoGate", "LMF-CLP", "ferr_clp_vs_nogate", "ClpNg"),
                    ):
                        def _err_t(r: dict[str, Any]) -> bool:
                            if not r["unlabelled_err_forced"]:
                                return False
                            if r["answerable"]:
                                return True
                            return not tier_fn(_extract_plain_final(r["pred_forced"]))
                        xa = [_err_t(r) for r in by_arm[a_arm]]
                        xb = [_err_t(r) for r in by_arm[b_arm]]
                        p_tier[pk] = _mcnemar_p([not v for v in xa], [not v for v in xb])
                        lines.append(f"\\newcommand{{\\Sa{mtag}{tier_tag}ErrA{psuf}}}{{{sum(xa)}}}")
                        lines.append(f"\\newcommand{{\\Sa{mtag}{tier_tag}ErrB{psuf}}}{{{sum(xb)}}}")
                    h_tier = _holm(p_tier)
                    lines.append(f"\\newcommand{{\\Sa{mtag}{tier_tag}PHolmFullG}}{{{_fmt_p(h_tier['ferr_fullgate_vs_full'])}}}")
                    lines.append(f"\\newcommand{{\\Sa{mtag}{tier_tag}PHolmClpNg}}{{{_fmt_p(h_tier['ferr_clp_vs_nogate'])}}}")
                    # Also export correct forced answerables denominator (for 3/112, 5/118)
                for ga, gtag in (("Isolated-Full+Gate", "FullG"), ("LMF-CLP", "Clp")):
                    n_corr_f = sum(1 for r in by_arm[ga] if r["answerable"] and r["correct_forced"])
                    lines.append(f"\\newcommand{{\\Sa{mtag}{gtag}CorrFAns}}{{{n_corr_f}}}")

    # Historical v2 cap-210 audit & original 11-test Holm outcomes (Appendix C & Finding 4)
    v2_rows_p = root / "experiments" / "results" / "exp2_v2_overhaul_results_rows.json"
    v2_res_p = root / "experiments" / "results" / "exp2_v2_overhaul_results.json"
    if v2_res_p.exists():
        v2_res = json.loads(v2_res_p.read_text(encoding="utf-8"))
        for r2 in v2_res["runs"]:
            mt2 = "FourB" if "4B" in r2["model_id"] else "NineB"
            for sk2, st2 in (("suite_a_v2", "Sa"), ("suite_b_multihop_v2", "Mh")):
                sd2 = r2[sk2]
                lines.append(f"\\newcommand{{\\vTwo{st2}{mt2}NgMonoP}}{{{_fmt_p(sd2['p_holm']['acc_clpng_vs_mono'])}}}")
    if v2_rows_p.exists():
        v2_rows = json.loads(v2_rows_p.read_text(encoding="utf-8"))
        for mr in v2_rows:
            mt2 = "FourB" if "4B" in mr["model_id"] else "NineB"
            for rk2, st2 in (("suite_a_rows", "Sa"), ("multihop_rag_rows", "Mh")):
                by2: dict[str, list[dict[str, Any]]] = {}
                for r in mr[rk2]:
                    by2.setdefault(r["arm"], []).append(r)
                ng_c = sum(1 for r in by2["LMF-CLP-NoGate"] if r["answerable"] and r["correct_allowed"])
                mo_c = sum(1 for r in by2["Mono-Lattice"] if r["answerable"] and r["correct_allowed"])
                lines.append(f"\\newcommand{{\\vTwo{st2}{mt2}NgC}}{{{ng_c}}}")
                lines.append(f"\\newcommand{{\\vTwo{st2}{mt2}MonoC}}{{{mo_c}}}")
            if "9B" in mr["model_id"]:
                by_a2: dict[str, list[dict[str, Any]]] = {}
                for r in mr["suite_a_rows"]:
                    by_a2.setdefault(r["arm"], []).append(r)
                rf = {r["qid"]: r for r in by_a2["Isolated-Full"] if r["answerable"]}
                rg = {r["qid"]: r for r in by_a2["Isolated-Full+Gate"] if r["answerable"]}
                qs = sorted(set(rf) & set(rg))
                uncap = [q for q in qs if (not rf[q]["hit_cap_forced"]) and (not rg[q]["hit_cap_forced"])]
                uf_e = sum(1 for q in uncap if rf[q]["unlabelled_err_forced"])
                ug_e = sum(1 for q in uncap if rg[q]["unlabelled_err_forced"])
                p_u = _mcnemar_p([not rf[q]["unlabelled_err_forced"] for q in uncap], [not rg[q]["unlabelled_err_forced"] for q in uncap])
                lines.append(f"\\newcommand{{\\vTwoNineBFullErrFAns}}{{{sum(1 for q in qs if rf[q]['unlabelled_err_forced'])}}}")
                lines.append(f"\\newcommand{{\\vTwoNineBFullGErrFAns}}{{{sum(1 for q in qs if rg[q]['unlabelled_err_forced'])}}}")
                lines.append(f"\\newcommand{{\\vTwoNineBFullCapF}}{{{sum(1 for r in by_a2['Isolated-Full'] if r['hit_cap_forced'])}}}")
                lines.append(f"\\newcommand{{\\vTwoNineBUncapFullErr}}{{{uf_e}}}")
                lines.append(f"\\newcommand{{\\vTwoNineBUncapFullGErr}}{{{ug_e}}}")
                lines.append(f"\\newcommand{{\\vTwoNineBUncapP}}{{{_fmt_p(p_u)}}}")

    # v4 diagnostic controls (untruncated aligned-prompt, cross-model swap, compact short dossier)
    v4_p = root / "experiments" / "results" / "exp2_v4_controls_h100_bf16.json"
    v4_rows_p = root / "experiments" / "results" / "exp2_v4_controls_rows.json"
    v4_txt_p = root / "experiments" / "results" / "exp2_v4_controls_texts.json"
    if v4_p.exists() and v4_rows_p.exists():
        v4 = json.loads(v4_p.read_text(encoding="utf-8"))
        v4_rows = json.loads(v4_rows_p.read_text(encoding="utf-8"))
        v4_texts = json.loads(v4_txt_p.read_text(encoding="utf-8")) if v4_txt_p.exists() else {}
        lines.append(f"\\newcommand{{\\vFourVllmVer}}{{{v4['vllm_version']}}}")
        lines.append(f"\\newcommand{{\\vFourTorchVer}}{{{v4['torch_version']}}}")
        v4_arm_tags = {
            "LMF-Summary-Untrunc": "SumU",
            "Mono-Lattice-Untrunc": "MonoU",
            "Mono-Lattice-Short": "MonoS",
            "CrossSwap-Mono-9BWrite": "SwapMono",
            "CrossSwap-Sum-9BWrite": "SwapSum",
            "CrossSwap-Mono-4BWrite": "SwapMono",
            "CrossSwap-Sum-4BWrite": "SwapSum",
        }
        v3_mh_by_m = {mid: mr["multihop_rag_rows"] for mid, mr in rows3_by_m.items()}
        v3_runs_by_m = {r["model_id"]: r["suite_b_multihop_v3"]["arms"] for r in exp3["runs"]}
        # Collect all 20 retrieval-vs-v4 raw p-values and focal 8 (MonoU + MonoS vs B/N)
        all20_p: dict[str, float] = {}
        focal8_p: dict[str, float] = {}
        for mid, mtag in (("Qwen/Qwen3.5-4B", "FourB"), ("Qwen/Qwen3.5-9B", "NineB")):
            full_tok = v3_runs_by_m[mid]["Isolated-Full"]["total_tokens"]
            ns_rows = [r for r in v3_mh_by_m[mid] if r["arm"] == "LMF-CLP-NoSup" and r["answerable"]]
            bm_rows = [r for r in v3_mh_by_m[mid] if r["arm"] == "LMF-BM25-NoOverlap" and r["answerable"]]
            ns_vec = [r["correct_allowed"] for r in ns_rows]
            bm_vec = [r["correct_allowed"] for r in bm_rows]
            ns_c = sum(ns_vec)
            bm_c = sum(bm_vec)
            n_ans_mh = len(ns_vec)
            # Export v4 arms with half-up integer rounding on saved context-char means and discordant W/L counts
            for aname, rec in v4["arms"][mid].items():
                atag = v4_arm_tags[aname]
                p = f"\\newcommand{{\\vFour{mtag}{atag}"
                lo, hi = rec["answerable_ci95"]
                lines.append(f"{p}Acc}}{{{rec['answerable_acc_pct']:.1f}}}")
                lines.append(f"{p}CiLo}}{{{lo:.1f}}}")
                lines.append(f"{p}CiHi}}{{{hi:.1f}}}")
                lines.append(f"{p}C}}{{{rec['correct_ans']}}}")
                lines.append(f"{p}A}}{{{rec['abstained_ans']}}}")
                lines.append(f"{p}W}}{{{rec['wrong_ans']}}}")
                lines.append(f"{p}Joint}}{{{rec['joint_160_acc_pct']:.1f}}}")
                # Half-up integer rounding from saved mean (2296.5 -> 2297)
                lines.append(f"{p}CtxC}}{{{_grouped(_round_half_up_int(rec['avg_context_chars']))}}}")
                lines.append(f"{p}IngCap}}{{{rec['ingest_cap_hits']}}}")
                lines.append(f"{p}IngCalls}}{{{rec['ingest_calls']}}}")
                lines.append(f"{p}TotK}}{{{_grouped(rec['total_tokens'] / 1000.0, 1)}}}")
                lines.append(f"{p}TokR}}{{{rec['total_tokens'] / max(1, full_tok):.2f}}}")
                # Exact count-derived differences (no subtracting rounded percentages!)
                diff_ns = 100.0 * (ns_c - rec["correct_ans"]) / max(1, n_ans_mh)
                diff_bm = 100.0 * (bm_c - rec["correct_ans"]) / max(1, n_ans_mh)
                lines.append(f"{p}DiffNs}}{{{diff_ns:+.1f}}}")
                lines.append(f"{p}DiffBmNo}}{{{diff_bm:+.1f}}}")
                av_rows = [r for r in v4_rows[mid][aname] if r["answerable"]]
                av = [r["correct_allowed"] for r in av_rows]
                w_ns = sum(1 for a, b in zip(ns_vec, av) if a and not b)
                l_ns = sum(1 for a, b in zip(ns_vec, av) if b and not a)
                w_bm = sum(1 for a, b in zip(bm_vec, av) if a and not b)
                l_bm = sum(1 for a, b in zip(bm_vec, av) if b and not a)
                lines.append(f"{p}WLNs}}{{{w_ns}/{l_ns}}}")
                lines.append(f"{p}WLBmNo}}{{{w_bm}/{l_bm}}}")
                p_ns = _mcnemar_p(ns_vec, av)
                p_bm = _mcnemar_p(bm_vec, av)
                lines.append(f"{p}PNs}}{{{_fmt_p(p_ns)}}}")
                lines.append(f"{p}PBmNo}}{{{_fmt_p(p_bm)}}}")
                all20_p[f"{mtag}_{atag}_Ns"] = p_ns
                all20_p[f"{mtag}_{atag}_BmNo"] = p_bm
                if atag in ("MonoU", "MonoS"):
                    focal8_p[f"{mtag}_{atag}_Ns"] = p_ns
                    focal8_p[f"{mtag}_{atag}_BmNo"] = p_bm
                if mtag == "NineB" and atag == "MonoU":
                    lo_n, hi_n = _paired_boot_ci_pct(ns_vec, av)
                    lo_b, hi_b = _paired_boot_ci_pct(bm_vec, av)
                    lines.append(f"\\newcommand{{\\vFourNineBMonoUDiffNsCiLo}}{{{lo_n:+.1f}}}")
                    lines.append(f"\\newcommand{{\\vFourNineBMonoUDiffNsCiHi}}{{{hi_n:+.1f}}}")
                    lines.append(f"\\newcommand{{\\vFourNineBMonoUDiffBmCiLo}}{{{lo_b:+.1f}}}")
                    lines.append(f"\\newcommand{{\\vFourNineBMonoUDiffBmCiHi}}{{{hi_b:+.1f}}}")
                    # Comparison-category share of net gain
                    comp_ns = sum(int(x["correct_allowed"]) - int(y["correct_allowed"]) for x, y in zip(ns_rows, av_rows) if x["category"] == "comparison_query")
                    comp_bm = sum(int(x["correct_allowed"]) - int(y["correct_allowed"]) for x, y in zip(bm_rows, av_rows) if x["category"] == "comparison_query")
                    lines.append(f"\\newcommand{{\\vFourNineBCompGainNs}}{{{comp_ns}}}")
                    lines.append(f"\\newcommand{{\\vFourNineBCompGainBm}}{{{comp_bm}}}")
                    lines.append(f"\\newcommand{{\\vFourNineBNetGainNs}}{{{ns_c - rec['correct_ans']}}}")
                    lines.append(f"\\newcommand{{\\vFourNineBNetGainBm}}{{{bm_c - rec['correct_ans']}}}")
            # Internal v4 paired tests
            t_v4 = v4["tests"][mid]
            for pk, suf in (
                ("sum_untrunc_vs_mono_untrunc", "SumVsMono"),
                ("mono_untrunc_vs_mono_short", "MonoUVsS"),
                ("mono_self_vs_mono_cross_writer", "MonoCross"),
                ("sum_self_vs_sum_cross_writer", "SumCross"),
            ):
                lines.append(f"\\newcommand{{\\vFour{mtag}PRaw{suf}}}{{{_fmt_p(t_v4['p_raw'][pk])}}}")
                lines.append(f"\\newcommand{{\\vFour{mtag}PHolm{suf}}}{{{_fmt_p(t_v4['p_holm'][pk])}}}")
            # Short-dossier query-token crossover vs BM25-NoOverlap and LMF-CLP-NoSup
            sh_rec = v4["arms"][mid]["Mono-Lattice-Short"]
            for cname, csuf in (("LMF-BM25-NoOverlap", "BmNo"), ("LMF-CLP-NoSup", "Ns")):
                r_q = v3_runs_by_m[mid][cname]["query_tokens"]
                save_per_q = (r_q - sh_rec["query_tokens"]) / 160.0
                cross_q = math.ceil(sh_rec["ingest_tokens"] / save_per_q) if save_per_q > 0 else 0
                lines.append(f"\\newcommand{{\\vFour{mtag}ShortCross{csuf}}}{{{cross_q:,}}}")
        # Export 8-test focal Holm and 20-test all-retrieval Holm for 9B MonoU
        h8 = _holm(focal8_p)
        h20 = _holm(all20_p)
        lines.append(f"\\newcommand{{\\vFourNineBMonoUHolmEightNs}}{{{_fmt_p(h8['NineB_MonoU_Ns'])}}}")
        lines.append(f"\\newcommand{{\\vFourNineBMonoUHolmEightBmNo}}{{{_fmt_p(h8['NineB_MonoU_BmNo'])}}}")
        lines.append(f"\\newcommand{{\\vFourNineBMonoUHolmTwentyNs}}{{{_fmt_p(h20['NineB_MonoU_Ns'])}}}")
        lines.append(f"\\newcommand{{\\vFourNineBMonoUHolmTwentyBmNo}}{{{_fmt_p(h20['NineB_MonoU_BmNo'])}}}")

        # Swap category recovery (4B->9B vs 9B->9B) and v4-vs-v3 9B Mono-Lattice paired McNemar
        u9_rows = [r for r in v4_rows["Qwen/Qwen3.5-9B"]["Mono-Lattice-Untrunc"] if r["answerable"]]
        sw9_rows = [r for r in v4_rows["Qwen/Qwen3.5-9B"]["CrossSwap-Mono-4BWrite"] if r["answerable"]]
        v3_m9_rows = sorted(
            [r for r in v3_mh_by_m["Qwen/Qwen3.5-9B"] if r["arm"] == "Mono-Lattice" and r["answerable"]],
            key=lambda x: x["qid"],
        )
        u9_sorted = sorted(u9_rows, key=lambda x: x["qid"])
        p_v4_vs_v3_m9 = _mcnemar_p(
            [bool(r["correct_allowed"]) for r in u9_sorted],
            [bool(r["correct_allowed"]) for r in v3_m9_rows],
        )
        lines.append(f"\\newcommand{{\\vFourNineBMonoUvsVThreeP}}{{{_fmt_p(p_v4_vs_v3_m9)}}}")
        sum9_chars = v4["arms"]["Qwen/Qwen3.5-9B"]["LMF-Summary-Untrunc"]["avg_context_chars"]
        mono9_chars = v4["arms"]["Qwen/Qwen3.5-9B"]["Mono-Lattice-Untrunc"]["avg_context_chars"]
        lines.append(f"\\newcommand{{\\vFourNineBMonoBrevPct}}{{{100.0 * (sum9_chars - mono9_chars) / sum9_chars:.1f}}}")
        for ck, csuf in (("inference_query", "Inf"), ("comparison_query", "Comp"), ("temporal_query", "Temp")):
            d_cat = sum(int(s["correct_allowed"]) - int(u["correct_allowed"]) for s, u in zip(sw9_rows, u9_rows) if u["category"] == ck)
            lines.append(f"\\newcommand{{\\vFourNineBSwapGain{csuf}}}{{{d_cat:+d}}}")

        # Tuple-level (77 tuples) and connected-component (9 blocks) dependence sensitivity for 9B MonoU vs B/N
        # Uses self-contained multihop_rag_qtuple_manifest.json (present in anonymous supplement without needing raw 11MB corpus)
        mh_man_p = root / "experiments" / "results" / "multihop_rag_qtuple_manifest.json"
        if mh_man_p.exists():
            mh_man = json.loads(mh_man_p.read_text(encoding="utf-8"))
            q_docs = {
                qid: tuple(sorted(qrec["required_docs"]))
                for qid, qrec in mh_man["queries"].items()
                if qrec["answerable"]
            }
            # Connected components over shared articles
            adj: dict[str, set[str]] = defaultdict(set)
            art_to_qs: dict[str, list[str]] = defaultdict(list)
            for qid, dtuple in q_docs.items():
                for d in dtuple:
                    art_to_qs[d].append(qid)
            for qlist in art_to_qs.values():
                for a in qlist:
                    for b in qlist:
                        if a != b:
                            adj[a].add(b)
            comp_id: dict[str, int] = {}
            cid = 0
            for qid in sorted(q_docs):
                if qid in comp_id:
                    continue
                stack = [qid]
                while stack:
                    cur = stack.pop()
                    if cur in comp_id:
                        continue
                    comp_id[cur] = cid
                    stack.extend(adj[cur])
                cid += 1
            lines.append(f"\\newcommand{{\\mhNumTuplesAns}}{{{len(set(q_docs.values()))}}}")
            lines.append(f"\\newcommand{{\\mhNumComponents}}{{{cid}}}")
            lines.append(f"\\newcommand{{\\mhGroupMinP}}{{{2 / 2 ** cid:.3f}}}")
            ns9 = {r["qid"]: int(r["correct_allowed"]) for r in v3_mh_by_m["Qwen/Qwen3.5-9B"] if r["arm"] == "LMF-CLP-NoSup" and r["answerable"]}
            bm9 = {r["qid"]: int(r["correct_allowed"]) for r in v3_mh_by_m["Qwen/Qwen3.5-9B"] if r["arm"] == "LMF-BM25-NoOverlap" and r["answerable"]}
            u9 = {r["qid"]: int(r["correct_allowed"]) for r in u9_rows}
            for ref_map, rsuf in ((ns9, "Ns"), (bm9, "BmNo")):
                tup_sums: dict[tuple[str, ...], int] = defaultdict(int)
                cmp_sums: dict[int, int] = defaultdict(int)
                for qid, dtuple in q_docs.items():
                    d = ref_map[qid] - u9[qid]
                    tup_sums[dtuple] += d
                    cmp_sums[comp_id[qid]] += d
                lines.append(f"\\newcommand{{\\vFourNineBMonoUTupP{rsuf}}}{{{_fmt_p(_exact_sign_flip_p(list(tup_sums.values())))}}}")
                lines.append(f"\\newcommand{{\\vFourNineBMonoUCmpP{rsuf}}}{{{_fmt_p(_exact_sign_flip_p(list(cmp_sums.values())))}}}")

        # 9B MultiHop-RAG scoring diagnostic sensitivity (normalized equality, 2 named aliases, + mh_043 negation rejection)
        def _norm_s(s: str) -> str:
            return " ".join(re.findall(r"[a-z0-9]+", s.lower()))

        def _g_strict(row: dict[str, Any]) -> bool:
            return _norm_s(_extract_plain_final(row["pred_allowed"])) == _norm_s(row["gold"])

        def _g_alias(row: dict[str, Any]) -> bool:
            p, g = _norm_s(_extract_plain_final(row["pred_allowed"])), _norm_s(row["gold"])
            return bool(row["correct_allowed"]) or ({p, g} in ({"true", "yes"}, {"alameda", "alameda research"}))

        def _g_alias_neg(row: dict[str, Any]) -> bool:
            return _g_alias(row) and not (
                row["qid"] == "mh_043" and "do not align" in _norm_s(_extract_plain_final(row["pred_allowed"]))
            )

        # Raw paired p-values for 9B Must-Answer No-Context vs BM25-NoOverlap and NoSup under released grader
        mh9_by = {}
        for r in v3_mh_by_m["Qwen/Qwen3.5-9B"]:
            if r["answerable"]:
                mh9_by.setdefault(r["arm"], []).append(r)
        for aname, rows_v4 in v4_rows["Qwen/Qwen3.5-9B"].items():
            mh9_by[aname] = [r for r in rows_v4 if r["answerable"]]
        mh4_by = {}
        for r in v3_mh_by_m["Qwen/Qwen3.5-4B"]:
            if r["answerable"]:
                mh4_by.setdefault(r["arm"], []).append(r)
        for aname, rows_v4 in v4_rows["Qwen/Qwen3.5-4B"].items():
            mh4_by[aname] = [r for r in rows_v4 if r["answerable"]]

        nc9_vec = [bool(r["correct_allowed"]) for r in mh9_by["No-Context"]]
        b9_vec = [bool(r["correct_allowed"]) for r in mh9_by["LMF-BM25-NoOverlap"]]
        n9_vec = [bool(r["correct_allowed"]) for r in mh9_by["LMF-CLP-NoSup"]]
        lines.append(f"\\newcommand{{\\MhNineBNoCtxVsBmNoRawP}}{{{_fmt_p(_mcnemar_p(nc9_vec, b9_vec))}}}")
        lines.append(f"\\newcommand{{\\MhNineBNoCtxVsNsRawP}}{{{_fmt_p(_mcnemar_p(nc9_vec, n9_vec))}}}")

        for g_tag, g_fn in (("Strict", _g_strict), ("Alias", _g_alias), ("AliasNeg", _g_alias_neg)):
            fam8: dict[str, float] = {}
            for mtag_g, mdict in (("FourB", mh4_by), ("NineB", mh9_by)):
                for ref_a, ref_t in (("LMF-BM25-NoOverlap", "BmNo"), ("LMF-CLP-NoSup", "Ns")):
                    rv = [g_fn(r) for r in mdict[ref_a]]
                    for dos_a, dos_t in (("Mono-Lattice-Untrunc", "MonoU"), ("Mono-Lattice-Short", "MonoS")):
                        dv = [g_fn(r) for r in mdict[dos_a]]
                        fam8[f"{mtag_g}_{dos_t}_{ref_t}"] = _mcnemar_p(rv, dv)
            h8_g = _holm(fam8)
            for ak, at in (
                ("No-Context", "NoCtx"),
                ("No-Context-AllowAbstain", "NoCtxAb"),
                ("LMF-BM25-NoOverlap", "BmNo"),
                ("LMF-CLP-NoSup", "Ns"),
                ("Mono-Lattice-Untrunc", "MonoU"),
            ):
                lines.append(f"\\newcommand{{\\MhNineBSens{g_tag}{at}}}{{{sum(g_fn(r) for r in mh9_by[ak])}}}")
            lines.append(f"\\newcommand{{\\MhNineBSens{g_tag}HolmBmNo}}{{{_fmt_p(h8_g['NineB_MonoU_BmNo'])}}}")
            lines.append(f"\\newcommand{{\\MhNineBSens{g_tag}HolmNs}}{{{_fmt_p(h8_g['NineB_MonoU_Ns'])}}}")
            if g_tag == "Alias":
                inf_ab = sum(g_fn(r) for r in mh9_by["No-Context-AllowAbstain"] if r["category"] == "inference_query")
                ret_infs = [
                    sum(g_fn(r) for r in mh9_by[ra] if r["category"] == "inference_query")
                    for ra in ("LMF-BM25", "LMF-BM25-NoOverlap", "LMF-CLP-NoSup", "LMF-CLP-NoGate")
                ]
                lines.append(f"\\newcommand{{\\MhNineBSensAliasInfAb}}{{{inf_ab}}}")
                lines.append(f"\\newcommand{{\\MhNineBSensAliasInfMin}}{{{min(ret_infs)}}}")
                lines.append(f"\\newcommand{{\\MhNineBSensAliasInfMax}}{{{max(ret_infs)}}}")

    lines += _email_macros(root) + _fixed_k_macros(root) + _repository_sample_macros(root) + _mail_question_macros(root)
    lines += _comparison_macros(accuracy_comparisons(root)) + _wrong_answer_macros(root)
    lines += _both_gradings_macros(root) + _verifier_news_macros(root) + _earlier_round_macros(root)
    lines.append(f"\\newcommand{{\\resultFiles}}{{{len(list((root / 'experiments' / 'results').glob('exp*.json'))) + 1}}}")
    # How many news questions the two largest groups of related questions hold
    manifest = json.loads((root / "experiments" / "results" / "multihop_rag_qtuple_manifest.json").read_text(encoding="utf-8"))
    group_sizes = Counter(_news_clusters(manifest).values())
    lines.append(f"\\newcommand{{\\frNewsTopTwo}}{{{sum(n for _, n in group_sizes.most_common(2))}}}")

    dedup: list[str] = []
    seen: set[str] = set()
    for ln in lines:
        if ln.startswith("\\newcommand{\\"):
            cname = ln.split("}", 1)[0]
            if cname in seen:
                continue
            seen.add(cname)
        dedup.append(ln)

    out_path.write_text("\n".join(dedup) + "\n", encoding="utf-8")
    print(f"Exported {len(dedup) - 1} verified v3 macros to {out_path}")


if __name__ == "__main__":
    main()
