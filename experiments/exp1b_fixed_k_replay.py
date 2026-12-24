"""How often could only a pull request's author read a joint note over its files?

WHAT IT DOES
    Experiment 1 asks whether any reviewer is on every file's roster. The email study asks whether anyone
    except the mailbox owner was sent every message. This script asks the email question of the pull requests,
    for notes that merge k = 2, 3, 5 or 10 of their files, so both can be drawn in one figure.
    In envoy, three teams own some files but the repository does not say who is in them. Experiment 1 guessed the
    members from the maintainers' stated areas. Here those files are left out, and the guess is one of several
    readings saved under "sensitivity".
HOW TO RUN (CPU, seconds, no network)
    python experiments/exp1b_fixed_k_replay.py
WHAT IT CHANGES
    Reads the saved pull requests and ownership rules and writes experiments/results/exp1b_fixed_k.json.

Exploratory: see Sections 8 to 10 of PREREG_EMAIL_AUDIENCE.md.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

import exp1_codeowners_trace as e1

WINDOW_SIZES = (2, 3, 5, 10)
MAX_FILES = 15  # as in Experiment 1
UNLISTED_TEAMS = {"@envoyproxy/api-shepherds", "@envoyproxy/docs-shepherds", "@envoyproxy/envoy-openssl-sync"}
MAX_SUBSETS = 300
BOOT_DRAWS, SEED = 10_000, 20261222


def interval(values: list[float]) -> dict[str, object]:
    """Mean over pull requests in percent, with a 95% bootstrap over pull requests."""
    x = 100.0 * np.asarray(values, dtype=float)
    rng = np.random.default_rng(SEED)
    draws = x[rng.integers(0, len(x), size=(BOOT_DRAWS, len(x)))].mean(axis=1)
    return {"pct": round(float(x.mean()), 5), "ci95": [round(float(v), 5) for v in np.percentile(draws, [2.5, 97.5])]}


def deciding_rules(spec: dict) -> dict[str, list[str]]:
    """The owners named by the last CODEOWNERS rule that matches a file, for each file where that rule names any."""
    found = {}
    for path in {f for pr in spec["prs"] for f in pr["files"][:MAX_FILES]}:
        for rule in reversed(spec["rules"]):
            if e1._match_codeowners_pattern(rule["pattern"], path):
                if rule["owners"]:
                    found[path] = [o.lower() for o in rule["owners"]]
                break
    return found


def listed_members_only(spec: dict) -> dict:
    """The same pull requests without files that belong to a team whose members the repository does not list."""
    if spec["kind"] != "github_codeowners":
        return spec
    unlisted = {f for f, owners in deciding_rules(spec).items() if UNLISTED_TEAMS & set(owners)}
    if not unlisted:
        return spec
    return {**spec, "prs": [{**pr, "files": [f for f in pr["files"][:MAX_FILES] if f not in unlisted]} for pr in spec["prs"]]}


def replay(spec: dict, inherit: bool | None = None) -> dict[str, object]:
    """One repository: share of joint notes only the author could read, and share nobody on a roster could read."""
    if inherit is None:
        inherit = spec["kind"] != "github_codeowners"
    acl, _, _ = e1.build_acl_for_repo(spec, inherit_parents=inherit, codeowners_mode="native_last_match")
    users = acl.users()
    return shares(spec["prs"], {f: frozenset(acl.audience(f, users)) for pr in spec["prs"] for f in pr["files"][:MAX_FILES]})


def shares(prs: list[dict], roster_of: dict[str, frozenset[str]]) -> dict[str, object]:
    """The measures behind replay, for pull requests whose files have the given reviewers."""
    rng = np.random.default_rng(SEED)
    author_only: dict[str, list[float]] = {"all_files": [], **{f"k{k}": [] for k in WINDOW_SIZES}}
    empty: dict[str, list[float]] = {unit: [] for unit in author_only}
    n_files: list[int] = []
    n_rosters: list[int] = []
    overlap: list[float] = []
    for pr in prs:
        files = pr["files"][:MAX_FILES]
        if len(files) < 2:
            continue
        rosters = [roster_of[path] for path in files]
        # Do all files have the same roster? If not, how often do two different rosters share a person?
        distinct = sorted(set(rosters), key=sorted)
        n_files.append(len(files))
        n_rosters.append(len(distinct))
        if len(distinct) > 1:
            overlap.append(float(np.mean([bool(a & b) for a, b in combinations(distinct, 2)])))
        for unit in author_only:
            k = len(files) if unit == "all_files" else int(unit[1:])
            if len(files) < k:
                continue
            if comb(len(files), k) <= MAX_SUBSETS:
                subsets = list(combinations(range(len(files)), k))
            else:
                subsets = [tuple(rng.choice(len(files), k, replace=False)) for _ in range(MAX_SUBSETS)]
            joint = [frozenset.intersection(*(rosters[i] for i in s)) for s in subsets]
            author_only[unit].append(float(np.mean([not j - {pr["author"]} for j in joint])))
            empty[unit].append(float(np.mean([not j for j in joint])))
    units: dict[str, object] = {
        unit: {"n_prs": len(author_only[unit]), "author_only": interval(author_only[unit]), "empty": interval(empty[unit])}
        for unit in author_only
        if author_only[unit]  # no pull request may touch enough files
    }
    rosters_within_pr = {
        "n_prs": len(n_rosters),
        "mean_files": round(float(np.mean(n_files)), 5),
        "mean_distinct_rosters": round(float(np.mean(n_rosters)), 5),
        "same_roster_pct": round(100.0 * float(np.mean([n == 1 for n in n_rosters])), 5),
        "n_prs_with_different_rosters": len(overlap),
        "different_rosters_sharing_a_person_pct": round(100.0 * float(np.mean(overlap)), 5) if overlap else None,
    }
    return {"units": units, "rosters_within_pr": rosters_within_pr}


def readings(spec: dict) -> dict[str, object]:
    """How the author-only share of a CODEOWNERS repository moves when files or teams are treated differently."""
    known = listed_members_only(spec)
    everyone = spec["default_maintainers"]
    maintainers = {m.lower() for m in everyone if not m.endswith("[bot]")}

    def share(prs: list[dict], rosters: dict[str, set[str]]) -> dict[str, object]:
        lost = [not set.intersection(*(rosters[f] for f in pr["files"])) - {pr["author"]} for pr in prs if len(pr["files"]) >= 2]
        return {"n_prs": len(lost), "n_lost": sum(lost), "pct": round(100.0 * sum(lost) / len(lost), 5)}

    def rosters_of(one: dict) -> dict[str, set[str]]:
        acl, _, _ = e1.build_acl_for_repo(one, inherit_parents=False, codeowners_mode="native_last_match")
        return {f: set(acl.audience(f, acl.users())) for pr in one["prs"] for f in pr["files"][:MAX_FILES]}

    def only(prs: list[dict], keep) -> list[dict]:
        return [{**pr, "files": [f for f in pr["files"][:MAX_FILES] if keep(f, pr)]} for pr in prs]

    rosters = rosters_of(known)
    ruled = deciding_rules(spec).keys() & rosters.keys()
    prs = only(known["prs"], lambda f, pr: True)
    anyone = set().union(*rosters.values()) | {pr["author"] for pr in prs}
    slots = [f for pr in prs for f in pr["files"] if len(pr["files"]) >= 2]
    out: dict[str, object] = {
        "files": len(slots),
        "files_with_a_rule_pct": round(100.0 * sum(f in ruled for f in slots) / len(slots), 5),
        "main": share(prs, rosters),
        # A file without a rule gets the maintainer list in the main reading. Here it restricts nobody instead.
        "files_without_a_rule_restrict_nobody": share(
            prs, {f: r if f in ruled else anyone for f, r in rosters.items()}),
        "two_or_more_files_with_a_rule": share(only(prs, lambda f, pr: f in ruled), rosters),
        "without_files_only_the_author_reviews": share(only(prs, lambda f, pr: bool(rosters[f] - {pr["author"]})), rosters),
        "maintainers_read_every_file": share(prs, {f: r | maintainers for f, r in rosters.items()}),
    }
    # Two different rosters that the rules spell out, so not the maintainer list that stands in for a missing rule
    pairs = []
    for pr in prs:
        written = sorted({frozenset(rosters[f]) for f in pr["files"] if f in ruled}, key=sorted)
        if len(pr["files"]) >= 2 and len(written) > 1:
            pairs.append([bool(a & b) for a, b in combinations(written, 2)])
    out["different_written_rosters"] = {
        "n_prs": len(pairs), "n_pairs": sum(map(len, pairs)),
        "sharing_a_person_mean_over_prs_pct": round(100.0 * float(np.mean([np.mean(x) for x in pairs])), 5),
        "sharing_a_person_all_pairs_pct": round(100.0 * float(np.mean([v for x in pairs for v in x])), 5),
    }
    unlisted = [t for t in spec["team_map"] if t.lower() in UNLISTED_TEAMS]
    if unlisted:
        docs = "@envoyproxy/docs-shepherds"
        swapped = lambda new: {**spec, "team_map": {**spec["team_map"], **new}}
        lost_files = [[f for f in pr["files"][:MAX_FILES] if f not in k["files"]] for pr, k in zip(spec["prs"], prs)]
        out["unlisted_teams"] = {
            "teams": sorted(unlisted), "files_left_out": sum(map(len, lost_files)), "prs_with_such_a_file": sum(map(bool, lost_files)),
            "members_guessed": share(only(spec["prs"], lambda f, pr: True), rosters_of(spec)),
            "docs_team_is_every_maintainer": share(only(spec["prs"], lambda f, pr: True), rosters_of(swapped({docs: everyone}))),
            "docs_team_is_one_guessed_member": share(
                only(spec["prs"], lambda f, pr: True), rosters_of(swapped({docs: spec["team_map"][docs][:1]}))),
            "all_three_are_every_maintainer": share(
                only(spec["prs"], lambda f, pr: True), rosters_of(swapped({t: everyone for t in unlisted}))),
        }
    return out


def measure(spec: dict) -> dict[str, object]:
    """Everything saved for one repository."""
    known = listed_members_only(spec)
    found = replay(known)
    out = {"repositories": found["units"], "rosters_within_pr": found["rosters_within_pr"]}
    if spec["kind"] == "github_codeowners":
        out["sensitivity"] = readings(spec)
        # Experiment 1's table for whole pull requests, again without the files left out above. The saved results of
        # Experiment 1 also predate a fix to the rule matcher that changes the roster of three files in vllm.
        out["whole_requests"] = [
            e1.evaluate_repo_ownership(known, inherit_parents=mode != "native_last_match", is_primary=mode == "native_last_match",
                                       codeowners_mode=mode)
            | {"raw_distinct_files": len({f for pr in spec["prs"] for f in pr["files"]})}
            for mode in ("native_last_match", "pattern_union", "root_inherited")
        ]
    else:  # the same shares if a directory's reviewers were not added to those of its parents
        out["only_the_nearest_roster"] = replay(known, inherit=False)["units"]["all_files"]
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1] / "experiments"
    specs = json.loads((root / "data" / "real_codeowners_prs.json").read_text(encoding="utf-8"))
    out = {"max_files": MAX_FILES, "max_subsets": MAX_SUBSETS, "bootstrap": {"draws": BOOT_DRAWS, "seed": SEED, "unit": "pull request"}}
    with ProcessPoolExecutor() as pool:
        for spec, found in zip(specs, pool.map(measure, specs)):
            for part, value in found.items():
                out.setdefault(part, {})[spec["repo"]] = value
    path = root / "results" / "exp1b_fixed_k.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
