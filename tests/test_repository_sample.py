"""The repository sample on invented repositories: who counts as a named person, which files stay, what is counted as lost."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import exp1c_repository_sample as sample

TEXT = """# reviewers
* @Ann @bob
/api/ @ann          # one person
/web/ @cat @dan-bot
/ops/ @org/team @ann
/mail/ @ann eve@x.org
/free/
!/api/x @bob
[Section] @bob
/gone/ @UNOWNED
"""


def test_rules_are_read_as_github_reads_them() -> None:
    rules = sample.parse(TEXT)
    assert [r["pattern"] for r in rules] == ["*", "/api/", "/web/", "/ops/", "/mail/", "/free/", "/gone/"]
    named = {f: sample.people(sample.deciding(rules, f)) for f in ("a.md", "api/x", "web/x", "ops/x", "mail/x", "free/x", "gone/x")}
    assert named == {"a.md": ["@ann", "@bob"], "api/x": ["@ann"], "web/x": ["@cat"], "ops/x": None, "mail/x": None, "free/x": None, "gone/x": None}
    assert sample.names_people(rules) == (3, 3 / 5)


def frame_row(text: str | None, **more: object) -> dict:
    return {"nameWithOwner": "o/r", "stargazerCount": 9, "isArchived": False, "a": None, "b": {"text": text}, "c": None, **more}


def test_which_repositories_count() -> None:
    enough = "* @a @b\n/x @c\n/y @d\n/z @e\n"
    assert len(sample.eligible([frame_row(enough)])) == 1
    assert sample.eligible([frame_row(enough, isArchived=True)]) == [] and sample.eligible([frame_row(None)]) == []
    assert sample.eligible([frame_row(enough.replace("@e", "@d"))]) == []  # four people
    assert len(sample.eligible([frame_row(enough + "/t @o/team\n")])) == 1  # four of five rules name only people
    assert sample.eligible([frame_row(enough + "/t @o/team\n/u @o/team\n")]) == []
    assert sample.owner_file(frame_row("root", a={"text": "first"})) == "first"


def test_what_counts_as_lost() -> None:
    chosen = {"repo": "o/r", "stars": 9, "people": 3, "rules": sample.parse("/a/ @ann @bob\n/b/ @bob @cat\n/c/ @cat\n/t/ @o/team\n")}
    pr = lambda author, *files, **more: {"author": author, "type": "User", "files": sorted(files), **more}
    prs = [
        pr("zoe", "a/1", "b/1"),            # bob reviews both
        pr("bob", "a/1", "b/1"),            # only bob, the author, reviews both: lost
        pr("zoe", "a/1", "c/1"),            # nobody reviews both: lost
        pr("zoe", "a/1", "a/2"),            # the same reviewers
        pr("cat", "a/1", "a/2", "c/1"),     # c/1 has no reviewer besides the author and is dropped
        pr("cat", "a/1", "c/1"),            # one file left: not counted
        pr("zoe", "a/1", "t/1", "none/1"),  # one file with known people: not counted
        pr("x", "a/1", "c/1", type="Bot"), pr("dependabot", "a/1", "c/1"),
    ]
    row = sample.one_repository((chosen, {"prs": prs, "unknown_owners": ["@bob", "@o/team"]}))
    main = row["main"]
    assert (main["n_prs"], main["n_lost"], main["lost_pct"]) == (5, 2, 40.0)
    assert (main["n_prs_with_several_rosters"], round(main["lost_pct_with_several_rosters"], 2)) == (3, 66.67)
    assert main["retention_pct"] == 100 * (1 / 2 + 0 + 0 + 1 + 1) / 5
    own = row["with_files_only_the_author_reviews"]
    assert (own["n_prs"], own["n_lost"]) == (6, 4)  # both pull requests by cat lose everyone else
    # Without bob: a/ is ann, b/ is cat, so zoe's first pull request is lost as well
    without_bob = row["only_owners_github_accepts"]
    assert (row["n_unknown_people"], without_bob["n_prs"], without_bob["n_lost"]) == (1, 5, 3)


def test_each_repository_counts_once() -> None:
    rows = [{"main": {"n_prs": n, "lost_pct": x}} for n, x in ((300, 0.0), (30, 60.0), (29, 90.0), (40, 30.0))]
    found = sample.summarize(rows)
    assert (found["n_repositories"], found["mean"], found["median"], found["at_zero"], found["above_25"], found["above_50"]) == (3, 30.0, 30.0, 1, 2, 1)
    assert found["ci95"] == [0.0, 60.0]


def test_the_published_shares_follow_from_the_saved_data() -> None:
    """Counts the lost pull requests of all sampled repositories again, with plain sets instead of the analysis code."""
    frame, pulls = sample.read_gz(sample.FRAME, lines=True), sample.read_gz(sample.PULLS)
    saved = json.loads((sample.ROOT / "results" / "exp1c_repository_sample.json").read_text(encoding="utf-8"))
    rows = {r["repo"]: r["main"] for r in saved["repositories"]}
    fetched = {r["repo"]: r["prs"] for r in pulls["repositories"]}
    shares = []
    for chosen in sample.eligible(frame):
        lost = counted = 0
        for pr in fetched[chosen["repo"]]:
            if pr["type"] != "User" or sample.is_bot(pr["author"]):  # bots and deleted accounts
                continue
            rules = [sample.deciding(chosen["rules"], f) for f in sorted(pr["files"])]
            others = [set(names) - {"@" + pr["author"].lower()} for r in rules if r and (names := sample.people(r))]
            others = [o for o in others if o][:15]
            if len(others) >= 2:
                counted += 1
                lost += not set.intersection(*others)
        assert (rows[chosen["repo"]]["n_prs"], rows[chosen["repo"]].get("n_lost", 0)) == (counted, lost), chosen["repo"]
        if counted >= sample.MIN_USABLE:
            shares.append(100 * lost / counted)
    assert (len(shares), round(sum(shares) / len(shares), 1), shares.count(0)) == (31, 20.0, 5)


def test_vllm_loses_its_reviewers_in_54_of_120_pull_requests() -> None:
    saved = json.loads((sample.ROOT / "results" / "exp1b_fixed_k.json").read_text(encoding="utf-8"))["sensitivity"]
    assert (saved["vllm-project/vllm"]["main"]["n_lost"], saved["vllm-project/vllm"]["main"]["n_prs"]) == (54, 120)
