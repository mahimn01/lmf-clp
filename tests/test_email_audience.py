"""Checks for experiments/exp3_email_audience.py on tiny hand-made mailboxes with known answers."""

from __future__ import annotations

import io
import math
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import exp3_email_audience as e3

DAY = 24 * 3600


def _msg(i: int, audience: set[int], subject: str = "budget", day: float = 0.0) -> e3.Message:
    return e3.Message(
        sender=min(audience), audience=frozenset(audience), timestamp=day * DAY, subject=subject,
        body_hash=str(i).encode(),
    )


def test_set_metrics_ignore_the_owner() -> None:
    owner = frozenset([0])
    # Reader 1 got both messages; readers 2 and 3 got one each.
    assert e3.set_metrics([frozenset([0, 1, 2]), frozenset([0, 1, 3])], owner) == (False, 0.5, 2, 4)
    # Nobody but the owner got both.
    assert e3.set_metrics([frozenset([0, 1]), frozenset([0, 2])], owner) == (True, 0.0, 0, 2)
    # Identical audiences lose nobody.
    assert e3.set_metrics([frozenset([0, 1, 2])] * 3, owner) == (False, 1.0, 6, 6)


def test_windows_do_not_overlap_and_drop_the_remainder() -> None:
    items = [_msg(i, {0, 1}) for i in range(7)]
    assert [[m.body_hash for m in w] for w in e3.windows(items, 3)] == [[b"0", b"1", b"2"], [b"3", b"4", b"5"]]
    assert e3.windows(items[:2], 3) == []


def test_same_audience_groups_cover_only_repeated_audiences() -> None:
    ann, both = frozenset([1]), frozenset([1, 2])
    # Four messages to Ann on days 0, 2, 3 and 9, and one to Ann and Bob on day 1.
    box = [(0.0, ann), (1.0 * DAY, both), (2.0 * DAY, ann), (3.0 * DAY, ann), (9.0 * DAY, ann)]
    share, same, recent = e3.same_audience_groups(box, 2)
    assert share == pytest.approx(0.8)  # the message to both people finds no partner
    assert same == pytest.approx([2.0, 6.0])  # days 0 to 2 and 3 to 9
    assert recent == pytest.approx([1.0, 1.0])  # days 0 to 1 and 2 to 3
    assert e3.same_audience_groups(box, 5)[0] == 0.0


def test_threads_split_on_silence_and_respect_size_limits() -> None:
    msgs = [_msg(0, {0, 1}, day=0), _msg(1, {0, 1}, day=29), _msg(2, {0, 1}, day=60), _msg(3, {0, 1}, day=61)]
    assert [len(t) for t in e3.threads(msgs)] == [2, 2]
    assert e3.threads([_msg(i, {0, 1}, day=i / 10) for i in range(16)]) == []  # longer than 15
    assert e3.threads([_msg(i, {0, 1}, subject="hi", day=i) for i in range(3)]) == []  # subject too short


def test_headers_join_folded_lines_and_keep_first_value() -> None:
    fields, body = e3.parse_headers(b"To: a@x.com,\r\n\tb@x.com\r\nSubject: RE: Fw: Plan\r\nTo: z@x.com\r\n\r\nhello: there\r\n")
    assert fields["to"] == "a@x.com, b@x.com"
    assert e3.PREFIX_RE.sub("", fields["subject"]) == "Plan"
    assert body == b"hello: there\n"


def _plain_groups(texts: list[str], k: int) -> list[list[int]]:
    """The rule for merging similar text written out word by word, as a check on the fast version."""
    bags = [Counter(re.findall(r"[a-z0-9]{2,}", text.lower())) for text in texts]
    n, spread = len(texts), Counter(w for bag in bags for w in bag)
    vectors = []
    for bag in bags:
        v = {w: (1 + math.log(c)) * math.log(n / spread[w]) for w, c in bag.items() if 2 <= spread[w] <= n / 2}
        size = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vectors.append({w: x / size for w, x in v.items()})
    free, out = set(range(n)), []
    for first in range(n):
        if first in free and len(free) >= k:
            free.discard(first)
            like = {i: sum(x * vectors[i].get(w, 0.0) for w, x in vectors[first].items()) for i in free}
            chosen = sorted(free, key=lambda i: (-round(like[i], 9), i))[: k - 1]
            free -= set(chosen)
            out.append([first, *chosen])
    return out


@pytest.mark.parametrize("seed", range(25))
def test_merging_by_similar_text_matches_the_rule_written_out(seed: int) -> None:
    rng = np.random.default_rng(seed)
    texts = [" ".join(f"Word{x}" for x in rng.zipf(1.6, rng.integers(0, 25)) if x < 60) + " a I" for _ in range(rng.integers(12, 40))]
    texts[5] = texts[2]  # equal texts must tie
    for k in (2, 3, 5):
        found = e3.similar_text_groups([e3.count_words(text) for text in texts], k)
        assert [group for group, _ in found] == _plain_groups(texts, k)
        assert all(-1e-9 <= similarity <= 1 + 1e-9 for _, similarity in found)


def test_similar_text_joins_topics_across_time() -> None:
    turbine, picnic = "turbine contract price number{}", "picnic saturday lake number{}"
    texts = [(turbine if i % 2 else picnic).format(i) for i in range(8)]
    found = e3.similar_text_groups([e3.count_words(text) for text in texts], 4)
    assert [sorted(group) for group, _ in found] == [[0, 2, 4, 6], [1, 3, 5, 7]]
    assert all(similarity == pytest.approx(1.0) for _, similarity in found)


def _archive(tmp_path: Path, files: dict[str, str]) -> Path:
    path = tmp_path / "mail.tar.gz"
    with tarfile.open(path, "w:gz") as tar:
        for name, text in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(text.encode())
            tar.addfile(info, io.BytesIO(text.encode()))
    return path


def _raw(sender: str, to: str, day: int, subject: str, body: str = "x") -> str:
    return f"Date: Mon, {day:02d} Jan 2001 10:00:00 -0800\nFrom: {sender}\nTo: {to}\nSubject: {subject}\n\n{body}\n"


def test_enron_pipeline_applies_every_cleaning_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(e3, "MIN_SETS_PER_MAILBOX", 1)
    me, ann, bob = "me@co.com", "ann@co.com", "bob@co.com"
    path = _archive(tmp_path, {
        "maildir/me-m/sent/1.": _raw(me, ann, 1, "Budget plan"),
        "maildir/me-m/all_documents/1.": _raw(me, ann, 1, "Budget plan"),  # duplicate copy
        "maildir/me-m/inbox/1.": _raw(ann, f"{me}, {bob}", 2, "RE: Budget plan"),
        "maildir/me-m/inbox/2.": _raw(bob, "all.staff@co.com", 3, "Notice to staff"),  # owner hidden
        "maildir/me-m/inbox/3.": _raw(bob, f"{me}, all.staff@co.com", 4, "Notice again"),  # list address
        "maildir/me-m/inbox/4.": _raw(me, me, 5, "Note to self"),  # nobody to lose
        "maildir/me-m/deals/1.": _raw(bob, me, 6, "Deal one"),
        "maildir/me-m/deals/2.": _raw(ann, me, 7, "Deal two"),
    })
    out = e3.run_enron(path)
    assert out["message_flow"] == {
        "unique_in_mailbox": 7, "owner_not_listed": 1, "has_list_like_address": 1,
        "only_owner_listed": 1, "kept": 4,
    }
    main = out["units"]["main"]
    # The thread shares Ann; the two deals share nobody but the owner.
    assert (main["thread"]["n_sets"], main["thread"]["owner_only"], main["thread"]["retention"]) == (1, 0.0, 1.0)
    assert (main["folder_k2"]["n_sets"], main["folder_k2"]["owner_only"]) == (1, 1.0)
    assert main["recent_k2"]["n_sets"] == 2
    # One random set per thread, of the same size.
    assert main["thread_random"]["n_sets"] == main["thread"]["n_sets"]
    # In the same mailbox, one of two consecutive pairs loses every reader, against the one folder pair.
    same = out["consecutive_in_folder_mailboxes"]["k2"]
    assert (same["n_mailboxes"], same["owner_only"], same["owner_only_difference"]) == (1, 0.5, 0.5)
    # Only one kept message has two other readers, so group mail alone forms no set at all.
    assert out["units"]["group_mail"]["recent_k2"]["n_sets"] == 0
    assert out["other_readers_per_message"] == {"mean": 1.25, "median": 1.0, "share_equal_to_one": 0.75}
    assert out["messages_per_thread"]["mean"] == 2.0
    # The two plan mails go to Ann and the two deals share only the owner, whatever they are merged by.
    assert (out["similar_text"]["k2"]["n_sets"], out["similar_text"]["k2"]["owner_only"]) == (2, 0.5)
    assert out["similar_text"]["k5"] == {"n_mailboxes": 0, "n_sets": 0}


def test_group_mail_keeps_only_messages_with_two_other_readers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(e3, "MIN_SETS_PER_MAILBOX", 1)
    me, ann, bob, cat = "me@co.com", "ann@co.com", "bob@co.com", "cat@co.com"
    path = _archive(tmp_path, {
        "maildir/me-m/sent/1.": _raw(me, f"{ann}, {bob}", 1, "Team update"),
        "maildir/me-m/inbox/1.": _raw(ann, me, 2, "Just for you"),
        "maildir/me-m/inbox/2.": _raw(ann, f"{me}, {cat}", 3, "Second update"),
    })
    unit = e3.run_enron(path)["units"]["group_mail"]["recent_k2"]
    # The two group messages are now neighbours and share Ann.
    assert (unit["n_sets"], unit["owner_only"], unit["retention"]) == (1, 0.0, 0.5)


def test_folder_mailboxes_are_compared_with_their_own_consecutive_mail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(e3, "MIN_SETS_PER_MAILBOX", 2)
    lost, kept = (True, 0.0, 0, 4), (False, 1.0, 4, 4)
    empty = {f"{unit}_k{k}": {} for unit in ("folder", "recent") for k in e3.WINDOW_SIZES}
    scored = empty | {
        "folder_k5": {"files a lot": [lost, kept], "one folder set": [kept], "no folders": []},
        "recent_k5": {"files a lot": [lost, lost, lost, kept], "one folder set": [kept, kept], "no folders": [kept, kept]},
    }
    out = e3.consecutive_in_folder_mailboxes(scored)["k5"]
    # Only the first mailbox has enough folder sets: 3 of 4 consecutive sets against 1 of 2 folder sets.
    assert (out["n_mailboxes"], out["owner_only"], out["owner_only_difference"]) == (1, 0.75, -0.25)


def test_eu_edges_with_one_sender_and_second_are_one_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import gzip

    monkeypatch.setattr(e3, "MIN_SETS_PER_MAILBOX", 1)
    path = tmp_path / "eu.txt.gz"
    with gzip.open(path, "wt") as fh:
        fh.write("1 2 100\n1 3 100\n2 1 200\n")
    out = e3.run_eu(path)
    assert (out["n_messages"], out["n_mailboxes_total"], out["mean_audience"]) == (2, 3, 2.5)
    # Persons 1 and 2 hold both messages, and each still shares the pair with the other.
    unit = out["units"]["main"]["recent_k2"]
    assert (unit["n_mailboxes"], unit["owner_only"], unit["retention"]) == (2, 0.0, 1.0)


def test_code_replay_sets_the_author_aside() -> None:
    import exp1b_fixed_k_replay as fixed_k

    rules = [{"pattern": "/a/", "owners": ["ann", "bob"]}, {"pattern": "/b/", "owners": ["ann", "cat"]}, {"pattern": "/c/", "owners": ["cat"]}]
    spec = {
        "repo": "x/y", "kind": "github_codeowners", "rules": rules, "default_team": "@x/core", "team_map": {"@x/core": ["dan"]},
        "prs": [{"author": "ann", "files": ["a/1", "b/1", "c/1"], "number": 1}],
    }
    found = fixed_k.replay(spec)
    out = found["units"]
    # a and b share only Ann, who wrote the change; a and c share nobody; b and c share Cat.
    assert out["k2"]["author_only"]["pct"] == pytest.approx(200 / 3, abs=1e-5)
    assert out["k2"]["empty"]["pct"] == pytest.approx(100 / 3, abs=1e-5)
    assert out["k3"]["author_only"]["pct"] == out["k3"]["empty"]["pct"] == 100.0
    assert "k5" not in out  # the change touches only three files
    # Three different rosters: a-b share Ann and b-c share Cat, but a-c share nobody.
    rosters = found["rosters_within_pr"]
    assert (rosters["same_roster_pct"], rosters["n_prs_with_different_rosters"]) == (0.0, 1)
    assert rosters["different_rosters_sharing_a_person_pct"] == pytest.approx(200 / 3, abs=1e-5)
    assert (rosters["mean_files"], rosters["mean_distinct_rosters"]) == (3.0, 3.0)
