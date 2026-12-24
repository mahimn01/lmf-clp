"""Do other popular repositories lose readers the way vllm does?

WHAT IT DOES
    Starts from GitHub's 1,000 most-starred repositories, keeps those whose CODEOWNERS file (the list of who reviews
    which files) names people, and asks of their merged pull requests: if an assistant merged notes on the changed
    files, how often would nobody except the author be a reviewer of all of them? The rules are fixed in
    PREREG_REPOSITORY_SAMPLE.md, which was written before any pull request was fetched.
HOW TO RUN
    python experiments/exp1c_repository_sample.py fetch      a few minutes; reads public data with the gh command
    python experiments/exp1c_repository_sample.py analyze    CPU, about a minute
WHAT IT CHANGES
    fetch writes experiments/data/repository_sample_prs.json.gz. analyze writes
    experiments/results/exp1c_repository_sample.json. Nothing is sent to GitHub except read requests.
"""

from __future__ import annotations

import gzip
import json
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

import exp1_codeowners_trace as e1
import exp1b_fixed_k_replay as e1b

ROOT = Path(__file__).resolve().parent
FRAME = ROOT / "data" / "repository_sample_frame.jsonl.gz"
PULLS = ROOT / "data" / "repository_sample_prs.json.gz"
MIN_PEOPLE, MIN_PEOPLE_RULES = 5, 0.8  # people named in the file; share of rules with an owner that name only people
MAX_PRS, CREATED_BEFORE = 300, "2026-12-23T00:00:00Z"
MAX_FETCHED_FILES, MAX_FILES = 40, e1b.MAX_FILES
MIN_USABLE = 30
KNOWN_BEFORE = ("vllm-project/vllm", "apache/airflow")  # their results were known when the plan was written
SEED = 20261224

QUERY = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: MERGED, orderBy: {field: CREATED_AT, direction: DESC}, first: 30, after: $cursor) {
      pageInfo { hasNextPage endCursor }
      nodes { number createdAt author { __typename login } files(first: 40) { nodes { path } } }
    }
  }
}"""


# ---- Who reviews a file ----

def parse(text: str) -> list[dict]:
    """The rules GitHub would read: comments dropped, unsupported patterns skipped, rules without an owner kept."""
    rules = []
    for line in text.splitlines():
        parts = line.split("#", 1)[0].split()
        if parts and not parts[0].startswith("!") and "[" not in parts[0]:
            rules.append({"pattern": parts[0], "owners": [t.lower() for t in parts[1:] if t.lower() != "@unowned"]})
    return rules


def is_bot(login: str) -> bool:
    """Accounts that are programs, by name. GitHub also marks most of them in the author's type."""
    return login.endswith(("[bot]", "-bot", "-robot")) or any(x in login for x in ("dependabot", "renovate", "github-actions"))


def people(rule: dict) -> list[str] | None:
    """The people a rule names, without bots. None if it names nobody, or also a team or an email address."""
    owners = [o for o in rule["owners"] if not is_bot(o)]
    return owners if owners and all(o.startswith("@") and "/" not in o for o in owners) else None


def owner_file(row: dict) -> str | None:
    """The CODEOWNERS text GitHub uses: .github/ first, then the root, then docs/."""
    return next((row[k]["text"] for k in "abc" if row.get(k) and row[k].get("text")), None)


def names_people(rules: list[dict]) -> tuple[int, float]:
    """Number of different people, and the share of rules with an owner that name only people."""
    owned = [r for r in rules if r["owners"]]
    named = {o for r in owned for o in r["owners"] if o.startswith("@") and "/" not in o and not is_bot(o)}
    return len(named), sum(people(r) is not None for r in owned) / len(owned) if owned else 0.0


def eligible(frame: list[dict]) -> list[dict]:
    """Repositories whose rules name enough people. Uses the CODEOWNERS text only."""
    out = []
    for row in frame:
        text = owner_file(row)
        if text is None or row["isArchived"]:
            continue
        rules = parse(text)
        n_people, share = names_people(rules)
        if n_people >= MIN_PEOPLE and share >= MIN_PEOPLE_RULES:
            out.append({"repo": row["nameWithOwner"], "stars": row["stargazerCount"], "people": n_people, "rules": rules})
    return out


# ---- Pull requests ----

def fetch_repo(repo: str) -> dict:
    """The latest merged pull requests of one repository, and GitHub's own complaints about its CODEOWNERS file."""
    owner, name = repo.split("/")
    prs, cursor = [], None
    while len(prs) < MAX_PRS:
        page = e1._gh_graphql(QUERY, {"owner": owner, "name": name, **({"cursor": cursor} if cursor else {})})
        found = page["data"]["repository"]["pullRequests"]
        for node in found["nodes"]:
            if node and node["createdAt"] < CREATED_BEFORE and len(prs) < MAX_PRS:
                who = node["author"] or {"__typename": "None", "login": ""}
                files = sorted({f["path"] for f in ((node["files"] or {}).get("nodes") or []) if f})
                prs.append({"number": node["number"], "created": node["createdAt"], "author": who["login"].lower(),
                            "type": who["__typename"], "files": files})
        if not found["pageInfo"]["hasNextPage"]:
            break
        cursor = found["pageInfo"]["endCursor"]
    errors = None
    for attempt in range(3):
        r = subprocess.run([e1.GH_BIN, "api", f"repos/{repo}/codeowners/errors"], capture_output=True, text=True)
        if r.returncode == 0:
            errors = json.loads(r.stdout)["errors"]
            break
        time.sleep(2 * (attempt + 1))
    unknown = None if errors is None else sorted({m.group(1).lower() for x in errors if x["kind"] == "Unknown owner"
                                                  for m in [re.search(r"make sure (?:the team )?(@\S+)", x["message"])] if m})
    return {"repo": repo, "prs": prs, "unknown_owners": unknown}


def fetch() -> None:
    frame = read_gz(FRAME, lines=True)
    chosen = eligible(frame)
    with ThreadPoolExecutor(6) as pool:
        found = list(pool.map(lambda r: fetch_repo(r["repo"]), chosen))
    body = {"fetched": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "created_before": CREATED_BEFORE, "repositories": found}
    PULLS.write_bytes(gzip.compress(json.dumps(body).encode(), mtime=0))
    print(f"{len(chosen)} repositories, {sum(len(r['prs']) for r in found)} pull requests")


def read_gz(path: Path, lines: bool = False) -> list | dict:
    text = gzip.decompress(path.read_bytes()).decode()
    return [json.loads(x) for x in text.splitlines()] if lines else json.loads(text)


# ---- Measures ----

def deciding(rules: list[dict], path: str) -> dict | None:
    """The last rule that matches a file."""
    return next((r for r in reversed(rules) if e1._match_codeowners_pattern(r["pattern"], path)), None)


def usable(prs: list[dict], rosters: dict[str, frozenset[str]], keep_authors_own: bool = False) -> list[dict]:
    """Pull requests by people, with the files that somebody besides the author reviews (at least two, at most 15)."""
    out = []
    for pr in prs:
        if pr.get("type", "User") != "User" or is_bot(pr["author"]):
            continue
        files = [f for f in pr["files"] if rosters.get(f, frozenset()) - (set() if keep_authors_own else {pr["author"]})]
        if len(files) >= 2:
            out.append({"author": pr["author"], "files": files[:MAX_FILES]})
    return out


def measures(prs: list[dict], rosters: dict[str, frozenset[str]]) -> dict:
    """Shares for one repository, with the code used for the six repositories of Experiment 1."""
    if not prs:
        return {"n_prs": 0}
    found = e1b.shares(prs, rosters)
    lost, kept, several = [], [], []
    for pr in prs:
        sets = [rosters[f] - {pr["author"]} for f in pr["files"]]
        joint = frozenset.intersection(*sets)
        smallest = min(map(len, sets))
        lost.append(not joint)
        kept.append(len(joint) / smallest if smallest else 0.0)
        several.append(len({rosters[f] for f in pr["files"]}) > 1)
    assert abs(100 * np.mean(lost) - found["units"]["all_files"]["author_only"]["pct"]) < 1e-4
    mixed = [x for x, s in zip(lost, several) if s]
    return {
        "n_prs": len(prs), "n_lost": int(sum(lost)), "lost_pct": round(100 * float(np.mean(lost)), 5),
        "ci95": found["units"]["all_files"]["author_only"]["ci95"], "retention_pct": round(100 * float(np.mean(kept)), 5),
        "by_k": {u: {"n_prs": v["n_prs"], "pct": v["author_only"]["pct"]} for u, v in found["units"].items() if u in ("k2", "k3", "k5")},
        "mean_files": found["rosters_within_pr"]["mean_files"], "mean_rosters": found["rosters_within_pr"]["mean_distinct_rosters"],
        "n_prs_with_several_rosters": len(mixed), "lost_pct_with_several_rosters": round(100 * float(np.mean(mixed)), 5) if mixed else None,
    }


def one_repository(args: tuple[dict, dict]) -> dict:
    """Every reading of one sampled repository."""
    chosen, found = args
    rules = chosen["rules"]
    paths = {f for pr in found["prs"] for f in pr["files"]}
    rosters = {}
    for f in paths:
        named = people(deciding(rules, f) or {"owners": []})
        if named:
            rosters[f] = frozenset(o[1:] for o in named)
    out = {"repo": chosen["repo"], "stars": chosen["stars"], "people": chosen["people"], "n_rules": len(rules),
           "n_rosters_in_file": len({frozenset(people(r)) for r in rules if people(r)}), "n_prs_examined": len(found["prs"]),
           "files_with_known_people_pct": round(100 * len(rosters) / max(1, len(paths)), 5), "main": measures(usable(found["prs"], rosters), rosters),
           "with_files_only_the_author_reviews": measures(usable(found["prs"], rosters, keep_authors_own=True), rosters)}
    if found["unknown_owners"] is not None:
        unknown = {o[1:] for o in found["unknown_owners"]}
        known = {f: r - unknown for f, r in rosters.items() if r - unknown}
        out["n_unknown_people"] = len({o[1:] for r in rules for o in people(r) or []} & unknown)
        out["only_owners_github_accepts"] = measures(usable(found["prs"], known), known)
    return out


def earlier_repository(spec: dict) -> dict:
    """The same reading for a repository of Experiment 1. Files owned by a team are left out here."""
    if spec["kind"] == "github_codeowners":
        rules = [{"pattern": r["pattern"], "owners": [o.lower() for o in r["owners"]]} for r in spec["rules"]]
        rosters = {f: frozenset(o[1:] for o in people(deciding(rules, f) or {"owners": []}) or []) for pr in spec["prs"] for f in pr["files"]}
    else:
        acl, _, _ = e1.build_acl_for_repo(spec, inherit_parents=True)
        rosters = {f: frozenset(acl.audience(f, acl.users())) for pr in spec["prs"] for f in pr["files"]}
    rosters = {f: r for f, r in rosters.items() if r}
    return {"repo": spec["repo"], "main": measures(usable(spec["prs"], rosters), rosters)}


def summarize(rows: list[dict], reading: str = "main", value: str = "lost_pct", least: int = MIN_USABLE, count: str = "n_prs") -> dict:
    """Each repository counts once. Bootstrap over repositories."""
    x = np.array([r[reading][value] for r in rows if reading in r and r[reading]["n_prs"] and r[reading][count] >= least], dtype=float)
    if not len(x):
        return {"n_repositories": 0}
    rng = np.random.default_rng(SEED)
    low, high = np.percentile(x[rng.integers(0, len(x), size=(e1b.BOOT_DRAWS, len(x)))].mean(axis=1), [2.5, 97.5])
    return {"n_repositories": len(x), "mean": round(float(x.mean()), 5), "ci95": [round(float(low), 5), round(float(high), 5)],
            "median": round(float(np.median(x)), 5), "quartiles": [round(float(v), 5) for v in np.percentile(x, [25, 75])],
            "at_zero": int((x == 0).sum()), **{f"above_{t}": int((x > t).sum()) for t in (10, 25, 50)}}


def analyze() -> None:
    frame, pulls = read_gz(FRAME, lines=True), read_gz(PULLS)
    chosen = {r["repo"]: r for r in eligible(frame)}
    found = {r["repo"]: r for r in pulls["repositories"]}
    assert chosen.keys() == found.keys()
    specs = json.loads((ROOT / "data" / "real_codeowners_prs.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(one_repository, [(chosen[r], found[r]) for r in chosen]))
        earlier = list(pool.map(earlier_repository, specs))
    kept = [r for r in rows if r["main"]["n_prs"] >= MIN_USABLE]
    texts = [owner_file(r) for r in frame if not r["isArchived"]]
    parsed = [parse(t) for t in texts if t is not None]
    out = {
        "fetched": pulls["fetched"],
        "steps": {"frame": len(frame), "fewest_stars": min(r["stargazerCount"] for r in frame), "archived": sum(r["isArchived"] for r in frame),
                  "with_file": len(parsed), "no_person_named": sum(names_people(p)[0] == 0 for p in parsed),
                  "eligible": len(chosen), "enough_pull_requests": len(kept)},
        "summary": {
            "main": summarize(kept),
            "without_the_two_known_before": summarize([r for r in kept if r["repo"] not in KNOWN_BEFORE]),
            "with_files_only_the_author_reviews": summarize(rows, "with_files_only_the_author_reviews"),
            "only_owners_github_accepts": summarize(rows, "only_owners_github_accepts"),
            "at_least_two_rosters_in_the_file": summarize([r for r in kept if r["n_rosters_in_file"] >= 2]),
            "at_least_ten_people": summarize([r for r in kept if r["people"] >= 10]),
            "pull_requests_with_several_rosters": summarize(kept, value="lost_pct_with_several_rosters", least=10, count="n_prs_with_several_rosters"),
            "retention": summarize(kept, value="retention_pct"),
            **{u: summarize([{"k": r["main"]["by_k"][u]} for r in kept if u in r["main"]["by_k"]], "k", "pct") for u in ("k2", "k3", "k5")},
        },
        "repositories": sorted(rows, key=lambda r: -r["stars"]),
        "experiment_1_repositories": earlier,
    }
    path = ROOT / "results" / "exp1c_repository_sample.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    {"fetch": fetch, "analyze": analyze}[sys.argv[1]]()
