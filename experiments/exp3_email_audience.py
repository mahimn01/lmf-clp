"""Who can reuse a memory entry built from someone's email?

WHAT IT DOES
    Email headers record who was actually sent each message. This script groups messages the way
    an assistant might when it writes one joint memory entry (a thread, a topic folder, recent mail)
    and asks whether anyone except the mailbox owner was sent every message in the group.
WHY
    Experiment 1 uses code-review rosters, which show who approves a file, not who can read it.
    Recipients are real, observed readers.
HOW TO RUN (CPU only, a few minutes, no language model; needs scipy)
    python experiments/exp3_email_audience.py --enron enron_mail_20150507.tar.gz \
        --eu email-Eu-core-temporal.txt.gz
WHAT IT CHANGES
    Reads the two public archives without unpacking them and writes one file of aggregates,
    experiments/results/exp3_email_audience.json. No address, name, subject or text is saved.

The rules were fixed in PREREG_EMAIL_AUDIENCE.md before any message was parsed. The "group_mail" variant, the
"thread_random" unit, "merge_by_audience", "shared_mail_error", "similar_text" and "consecutive_in_folder_mailboxes" were
added later (Sections 8 and 10 to 13 of the plan) and are exploratory.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import tarfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from zlib import crc32

import numpy as np

ENRON_SHA256 = "b3da1b3fe0369ec3140bb4fbce94702c33b7da810ec15d718b3fadf5cd748ca7"
EU_SHA256 = "f6cc93249978e59d1aba111b55ea10ec553917419a3be1210012b5db3580efa6"

SENT_FOLDERS = {"sent", "sent_items", "_sent_mail"}
SYSTEM_FOLDERS = SENT_FOLDERS | {
    "inbox", "deleted_items", "all_documents", "discussion_threads", "notes_inbox",
    "calendar", "contacts", "personal", "tasks", "to_do", "outbox", "drafts",
}
WINDOW_SIZES = (2, 3, 5, 10)
HEADLINE_K = 5
THREAD_GAP_SECONDS = 30 * 24 * 3600
THREAD_MIN, THREAD_MAX = 2, 15
MIN_SETS_PER_MAILBOX = 10
MIN_OWNER_SENDER_SHARE = 0.01
BOOT_DRAWS, BOOT_SEED = 10_000, 20261222

ADDRESS_RE = re.compile(r"[a-z0-9._%+'&/=\-]+@[a-z0-9.\-]+\.[a-z]{2,}")
WORD_RE = re.compile(r"[a-z0-9]{2,}")
PREFIX_RE = re.compile(r"^\s*(?:(?:re|fw|fwd)\s*(?:\[\d+\])?\s*:\s*)+", re.IGNORECASE)

Audience = frozenset[int]
WordCounts = tuple[np.ndarray, np.ndarray]  # hashes of the distinct words of a text, and how often each occurs


@dataclass(frozen=True)
class Message:
    """One email, reduced to what the metrics need. Addresses are integers, not text."""

    sender: int
    audience: Audience  # sender plus every listed recipient
    timestamp: float
    subject: str
    body_hash: bytes

    @property
    def key(self) -> tuple[int, float, str, bytes]:
        return self.sender, self.timestamp, self.subject, self.body_hash


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------- metrics


def set_metrics(audiences: Sequence[Audience], owner: Audience) -> tuple[bool, float, int, int]:
    """Score one evidence set, ignoring the owner, who can always read their own mailbox.

    Returns (only the owner can read the joint entry, retention against the smallest audience,
    reader-message pairs the joint entry still serves, all reader-message pairs).
    """
    others = [a - owner for a in audiences]
    joint = frozenset.intersection(*others)
    smallest = min(len(o) for o in others)
    pairs = sum(len(o) for o in others)
    return not joint, len(joint) / smallest, len(joint) * len(others), pairs


def windows(items: Sequence[Message], k: int) -> list[list[Message]]:
    """Cut a time-ordered list into groups of k, dropping any short remainder."""
    return [list(items[i : i + k]) for i in range(0, len(items) - k + 1, k)]


def threads(items: Iterable[Message]) -> list[list[Message]]:
    """Group messages by subject line, starting a new thread after a 30-day silence."""
    by_subject: dict[str, list[Message]] = defaultdict(list)
    for msg in items:
        if len(msg.subject) >= 5:
            by_subject[msg.subject].append(msg)
    out: list[list[Message]] = []
    for group in by_subject.values():
        group.sort(key=lambda m: m.timestamp)
        current = [group[0]]
        for prev, msg in zip(group, group[1:]):
            if msg.timestamp - prev.timestamp > THREAD_GAP_SECONDS:
                out.append(current)
                current = []
            current.append(msg)
        out.append(current)
    return [t for t in out if THREAD_MIN <= len(t) <= THREAD_MAX]


def summarize(per_mailbox: dict[str, list[tuple[bool, float, int, int]]]) -> dict[str, object]:
    """Average within each mailbox, then across mailboxes, with a bootstrap over mailboxes."""
    kept = {box: rows for box, rows in per_mailbox.items() if len(rows) >= MIN_SETS_PER_MAILBOX}
    if not kept:
        return {"n_mailboxes": 0, "n_sets": 0}
    table = np.array([
        [
            np.mean([r[0] for r in rows]),
            np.mean([r[1] for r in rows]),
            sum(r[2] for r in rows) / sum(r[3] for r in rows),
        ]
        for rows in kept.values()
    ])
    rng = np.random.default_rng(BOOT_SEED)
    draws = table[rng.integers(0, len(table), size=(BOOT_DRAWS, len(table)))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    out: dict[str, object] = {
        "n_mailboxes": len(kept),
        "n_sets": sum(len(rows) for rows in kept.values()),
        "median_mailbox_owner_only": round(float(np.median(table[:, 0])), 6),
        "set_weighted_owner_only": round(
            float(np.mean([r[0] for rows in kept.values() for r in rows])), 6
        ),
    }
    for i, name in enumerate(("owner_only", "retention", "access_kept")):
        # Six decimals here, so percentages are rounded only once, when the paper prints them
        out[name] = round(float(table[:, i].mean()), 6)
        out[f"{name}_ci95"] = [round(float(low[i]), 6), round(float(high[i]), 6)]
    return out


def consecutive_in_folder_mailboxes(scored: dict[str, dict[str, list[tuple[bool, float, int, int]]]]) -> dict[str, dict[str, object]]:
    """Consecutive mail in only those mailboxes that the folder row of the same size covers.

    owner_only_difference is folder minus consecutive, averaged over these mailboxes.
    """
    out: dict[str, dict[str, object]] = {}
    for k in WINDOW_SIZES:
        folder = {box: rows for box, rows in scored[f"folder_k{k}"].items() if len(rows) >= MIN_SETS_PER_MAILBOX}
        consecutive = {box: scored[f"recent_k{k}"][box] for box in folder}
        out[f"k{k}"] = row = summarize(consecutive)
        # The comparison is only like for like if no mailbox drops out on either side
        assert row["n_mailboxes"] == len(folder), (k, row["n_mailboxes"], len(folder))
        if folder:
            gap = np.array([np.mean([r[0] for r in folder[box]]) - np.mean([r[0] for r in consecutive[box]]) for box in folder])
            draws = gap[np.random.default_rng(BOOT_SEED).integers(0, len(gap), size=(BOOT_DRAWS, len(gap)))].mean(axis=1)
            row["owner_only_difference"] = round(float(gap.mean()), 6)
            row["owner_only_difference_ci95"] = [round(float(v), 6) for v in np.percentile(draws, [2.5, 97.5])]
    return out


def shared_mail_error(per_mailbox: dict[str, list[tuple[bool, float, int, int]]], holders: Iterable[Iterable[str]]) -> dict[str, float]:
    """Standard error of the owner-only share, in points, with and without the mail that mailboxes share.

    holders gives the mailboxes that hold each message. The second error also counts how the deviations of two
    mailboxes move together whenever they hold a common message.
    """
    share = {box: float(np.mean([r[0] for r in rows])) for box, rows in per_mailbox.items() if len(rows) >= MIN_SETS_PER_MAILBOX}
    if not share:
        return {}
    place = {box: i for i, box in enumerate(share)}
    gap = np.array(list(share.values()))
    gap = gap - gap.mean()
    tied = np.eye(len(gap), dtype=bool)
    for boxes in holders:
        found = [place[b] for b in boxes if b in place]
        tied[np.ix_(found, found)] = True
    return {
        "mailboxes_independent": round(100 * float(np.sqrt(gap @ gap)) / len(gap), 4),
        "mailboxes_sharing_mail_dependent": round(100 * float(np.sqrt(gap @ tied @ gap)) / len(gap), 4),
        "mean_mailboxes_sharing_mail": round(float(tied.sum()) / len(gap) - 1, 1),
    }


def same_audience_groups(messages: Sequence[tuple[float, Audience]], k: int) -> tuple[float, list[float], list[float]]:
    """Merge only messages that went to exactly the same other readers, k at a time.

    Takes one mailbox as (time, other readers) in time order. Returns the share of its messages that fit into such
    groups, the days each group spans, and the days that k consecutive messages of any audience span.
    """
    streams: dict[Audience, list[float]] = defaultdict(list)
    for stamp, others in messages:
        streams[others].append(stamp)

    def spans(stamps: Sequence[float]) -> list[float]:
        return [(stamps[i + k - 1] - stamps[i]) / 86400 for i in range(0, len(stamps) - k + 1, k)]

    same = [days for stamps in streams.values() for days in spans(stamps)]
    return k * len(same) / len(messages), same, spans([stamp for stamp, _ in messages])


def merge_by_audience(mailboxes: dict[str, list[tuple[float, Audience]]]) -> dict[str, dict[str, object]]:
    """Coverage and time span of same-audience groups, over the mailboxes in the matching recent-mail row."""
    out: dict[str, dict[str, object]] = {}
    for k in WINDOW_SIZES:
        found = [same_audience_groups(m, k) for m in mailboxes.values() if len(m) // k >= MIN_SETS_PER_MAILBOX]
        if not found:
            continue
        share = np.array([f[0] for f in found])
        rng = np.random.default_rng(BOOT_SEED)
        draws = share[rng.integers(0, len(share), size=(BOOT_DRAWS, len(share)))].mean(axis=1)
        timed = [f for f in found if f[1]]

        def typical_days(which: int) -> float | None:
            return round(float(np.median([np.median(f[which]) for f in timed])), 3) if timed else None

        out[f"k{k}"] = {
            "n_mailboxes": len(found),
            "coverage": round(float(share.mean()), 6),
            "coverage_ci95": [round(float(v), 6) for v in np.percentile(draws, [2.5, 97.5])],
            "n_mailboxes_with_a_group": len(timed),
            "median_days_same_audience": typical_days(1),
            "median_days_recent_mail": typical_days(2),
        }
    return out


def count_words(text: str) -> WordCounts:
    """The words of a text as numbers, so that no text is carried past parsing."""
    found = Counter(WORD_RE.findall(text.lower()))
    return np.fromiter((crc32(w.encode()) for w in found), np.uint32, len(found)), np.fromiter(found.values(), np.int32, len(found))


def similar_text_groups(texts: Sequence[WordCounts], k: int) -> list[tuple[list[int], float]]:
    """Merge messages with similar text, k at a time. Texts come in time order.

    Each message that is still free opens a group and takes its k - 1 most similar free messages, wherever they are in time.
    Returns the positions in each group, and the mean similarity to the message that opened it.
    """
    from scipy import sparse

    n = len(texts)
    row = np.repeat(np.arange(n), [len(words) for words, _ in texts])
    _, column, spread = np.unique(np.concatenate([words for words, _ in texts]), return_inverse=True, return_counts=True)
    count = np.concatenate([c for _, c in texts])
    # A word in one message only, or in more than half of them, says nothing about which messages belong together
    keep = (spread[column] >= 2) & (spread[column] <= n / 2)
    weight = (1 + np.log(count[keep])) * np.log(n / spread[column[keep]])
    length = np.sqrt(np.bincount(row[keep], weight**2, minlength=n))
    table = sparse.csr_matrix((weight / length[row[keep]], (row[keep], column[keep])), shape=(n, len(spread)))
    free = np.ones(n, dtype=bool)
    groups = []
    for first in range(n):
        if not free[first]:
            continue
        free[first] = False
        if free.sum() < k - 1:
            break
        # Rounded, so that equal similarities tie on every machine and the earlier message wins
        similar = np.where(free, np.round(table @ table[first].toarray().ravel(), 9), -1.0)
        chosen = np.argsort(-similar, kind="stable")[: k - 1]
        free[chosen] = False
        groups.append(([first, *chosen.tolist()], float(similar[chosen].mean())))
    return groups


def merge_by_text(mailboxes: dict[str, tuple[list[Message], Audience]], words: dict[object, WordCounts]) -> dict[str, dict[str, object]]:
    """Who may read an entry that merges messages with similar text, for every group size and for the closest quarter of groups."""
    def groups_of(job: tuple[str, int]) -> list[tuple[list[int], float]]:
        box, k = job
        return similar_text_groups([words[m.key] for m in mailboxes[box][0]], k)

    # Large mailboxes first, so that the four threads finish at about the same time
    order = sorted(mailboxes, key=lambda box: -len(mailboxes[box][0]))
    jobs = [(box, k) for box in order for k in WINDOW_SIZES if len(mailboxes[box][0]) // k >= MIN_SETS_PER_MAILBOX]
    with ThreadPoolExecutor(4) as pool:
        found = dict(zip(jobs, pool.map(groups_of, jobs)))
    scored: dict[str, dict[str, list[tuple[bool, float, int, int]]]] = {f"k{k}": {} for k in WINDOW_SIZES}
    closest = scored[f"k{HEADLINE_K}_closest_quarter"] = {}
    likeness: list[tuple[float, float]] = []
    for box in mailboxes:
        messages, owner = mailboxes[box]
        for k in WINDOW_SIZES:
            if (box, k) not in found:
                continue
            groups = found[box, k]
            rows = scored[f"k{k}"][box] = [set_metrics([messages[i].audience for i in group], owner) for group, _ in groups]
            if k == HEADLINE_K:
                best = sorted(range(len(groups)), key=lambda g: -groups[g][1])[: len(groups) // 4]
                closest[box] = [rows[g] for g in best]
                if len(best) >= MIN_SETS_PER_MAILBOX:
                    likeness.append((float(np.mean([s for _, s in groups])), float(np.mean([groups[g][1] for g in best]))))
    out = {unit: summarize(rows) for unit, rows in scored.items()}
    if likeness:
        out["mean_similarity"] = dict(zip(("all_groups", "closest_quarter"), np.round(np.mean(likeness, axis=0), 4).tolist()))
    return out


def describe(counts: Sequence[int]) -> dict[str, float]:
    x = np.asarray(counts)
    return {"mean": round(float(x.mean()), 3), "median": float(np.median(x)), "share_equal_to_one": round(float((x == 1).mean()), 4)}


# ---------------------------------------------------------------- Enron


class AddressBook:
    """Turns addresses into integers so no text is carried past parsing."""

    def __init__(self) -> None:
        self._ids: dict[str, int] = {}

    def ids(self, header: str) -> list[int]:
        found = (a.strip(".'-/") for a in ADDRESS_RE.findall(header.lower()))
        return [self._ids.setdefault(a, len(self._ids)) for a in found]

    def __len__(self) -> int:
        return len(self._ids)


def parse_headers(raw: bytes) -> tuple[dict[str, str], bytes]:
    """Split a raw message into its first-seen headers (folded lines joined) and its body."""
    head, _, body = raw.replace(b"\r\n", b"\n").partition(b"\n\n")
    fields: dict[str, str] = {}
    name = ""
    for line in head.decode("latin-1").split("\n"):
        if line[:1] in (" ", "\t"):
            if name:
                fields[name] += " " + line.strip()
            continue
        label, sep, value = line.partition(":")
        name = label.strip().lower() if sep else ""
        if name in fields:
            name = ""
        elif name:
            fields[name] = value.strip()
    return fields, body


def load_enron(path: Path) -> tuple[dict[str, dict[str, list[Message]]], dict[str, int], dict[object, WordCounts]]:
    """Read the archive once. Returns mailbox -> folder path -> messages, drop counts, and the words behind each message key."""
    book = AddressBook()
    words: dict[object, WordCounts] = {}
    boxes: dict[str, dict[str, list[Message]]] = defaultdict(lambda: defaultdict(list))
    counts: Counter[str] = Counter()
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            parts = member.name.split("/")
            if not member.isfile() or len(parts) < 4:
                continue
            counts["files"] += 1
            handle = tar.extractfile(member)
            assert handle is not None
            fields, body = parse_headers(handle.read())
            sender = book.ids(fields.get("from", ""))
            listed = [a for f in ("to", "cc", "bcc") for a in book.ids(fields.get(f, ""))]
            if not sender or not listed:
                counts["dropped_no_sender_or_recipient"] += 1
                continue
            try:
                stamp = parsedate_to_datetime(fields.get("date", "")).timestamp()
            except (TypeError, ValueError, OverflowError):
                counts["dropped_bad_date"] += 1
                continue
            subject = " ".join(PREFIX_RE.sub("", fields.get("subject", "")).lower().split())
            message = Message(
                sender=sender[0],
                audience=frozenset([sender[0], *listed]),
                timestamp=stamp,
                subject=subject,
                body_hash=hashlib.blake2b(b"".join(body.split()), digest_size=8).digest(),
            )
            boxes[parts[1]]["/".join(parts[2:-1])].append(message)
            if message.key not in words:
                words[message.key] = count_words(f"{subject}\n{body.decode('latin-1')}")
    counts["distinct_addresses"] = len(book)
    return boxes, dict(counts), words


def owner_addresses(folders: dict[str, list[Message]]) -> Audience:
    """The owner is whoever sends the mail in the sent folders (at least 1% of it per address)."""
    senders = Counter(
        m.sender for path, msgs in folders.items() if path.split("/")[0] in SENT_FOLDERS for m in msgs
    )
    total = sum(senders.values())
    return frozenset(a for a, n in senders.items() if n >= MIN_OWNER_SENDER_SHARE * total)


def dedupe(messages: Iterable[Message]) -> list[Message]:
    """Keep one copy of each message, in time order."""
    return sorted({m.key: m for m in messages}.values(), key=lambda m: m.timestamp)


def is_owner_created(folder: str) -> bool:
    parts = folder.split("/")
    return parts[0] not in SYSTEM_FOLDERS or len(parts) > 1


def run_enron(path: Path) -> dict[str, object]:
    boxes, counts, words = load_enron(path)
    owners = {box: owner_addresses(folders) for box, folders in boxes.items()}
    usable = {box: folders for box, folders in boxes.items() if owners[box]}

    # A list address never sends mail and carried at least one message whose owner was not listed.
    every_sender = {m.sender for folders in boxes.values() for msgs in folders.values() for m in msgs}
    on_hidden: set[int] = set()
    for box, folders in usable.items():
        for msgs in folders.values():
            for m in msgs:
                if not m.audience & owners[box]:
                    on_hidden |= m.audience
    list_like = on_hidden - every_sender

    unit_names = ["thread", "thread_random"] + [f"{u}_k{k}" for u in ("folder", "recent") for k in WINDOW_SIZES]
    results: dict[str, object] = {}
    holders: dict[tuple[int, float, str, bytes], set[str]] = defaultdict(set)
    flow: Counter[str] = Counter()
    readers: list[int] = []
    lengths: list[int] = []
    timed: dict[str, list[tuple[float, Audience]]] = {}
    cleaned: dict[str, tuple[list[Message], Audience]] = {}
    for variant in ("main", "with_hidden_and_lists", "group_mail"):
        rng = np.random.default_rng(BOOT_SEED)
        scored: dict[str, dict[str, list[tuple[bool, float, int, int]]]] = {
            u: defaultdict(list) for u in unit_names
        }
        for box, folders in usable.items():
            owner = owners[box]

            def keep(m: Message) -> bool:
                if len(m.audience - owner) < (2 if variant == "group_mail" else 1):
                    return False
                if variant == "with_hidden_and_lists":
                    return True
                return bool(m.audience & owner) and not m.audience & list_like

            mailbox = dedupe(m for msgs in folders.values() for m in msgs)
            clean = [m for m in mailbox if keep(m)]
            if variant == "main":
                flow["unique_in_mailbox"] += len(mailbox)
                flow["owner_not_listed"] += sum(not m.audience & owner for m in mailbox)
                flow["has_list_like_address"] += sum(
                    bool(m.audience & owner and m.audience & list_like) for m in mailbox
                )
                flow["only_owner_listed"] += sum(not m.audience - owner for m in mailbox)
                flow["kept"] += len(clean)
                for m in clean:
                    holders[m.key].add(box)

            found = threads(clean)
            if variant == "main":
                readers.extend(len(m.audience - owner) for m in clean)
                timed[box] = [(m.timestamp, m.audience - owner) for m in clean]
                cleaned[box] = clean, owner
                lengths.extend(len(t) for t in found)
            # Same number of messages as each thread, drawn at random from the same mailbox
            shuffled = [[clean[i] for i in rng.choice(len(clean), len(t), replace=False)] for t in found]
            groups: dict[str, list[list[Message]]] = {"thread": found, "thread_random": shuffled}
            topic = [
                [m for m in dedupe(msgs) if keep(m)]
                for path_, msgs in folders.items() if is_owner_created(path_)
            ]
            for k in WINDOW_SIZES:
                groups[f"folder_k{k}"] = [w for msgs in topic for w in windows(msgs, k)]
                groups[f"recent_k{k}"] = windows(clean, k)
            for unit, sets in groups.items():
                scored[unit][box] = [set_metrics([m.audience for m in s], owner) for s in sets]
        results[variant] = {unit: summarize(rows) for unit, rows in scored.items()}
        if variant == "main":
            errors = {u: shared_mail_error(scored[u], holders.values()) for u in ("thread", f"recent_k{HEADLINE_K}")}
            like_for_like = consecutive_in_folder_mailboxes(scored)

    copies = [len(boxes_) for boxes_ in holders.values()]
    return {
        "archive_sha256": ENRON_SHA256,
        "n_mailboxes_total": len(boxes),
        "n_mailboxes_with_owner": len(usable),
        "parse_counts": counts,
        "message_flow": dict(flow),
        "n_list_like_addresses": len(list_like),
        "copies_per_message": {
            "unique_messages": len(copies),
            "mean_mailboxes_holding": round(sum(copies) / len(copies), 4),
            "share_in_two_or_more": round(sum(n > 1 for n in copies) / len(copies), 4),
        },
        "other_readers_per_message": describe(readers),
        "messages_per_thread": describe(lengths) if lengths else None,
        "merge_by_audience": merge_by_audience(timed),
        "similar_text": merge_by_text(cleaned, words),
        "consecutive_in_folder_mailboxes": like_for_like,
        "shared_mail_error": errors,
        "units": results,
    }


# ---------------------------------------------------------------- EU institution


def run_eu(path: Path) -> dict[str, object]:
    """Edges sharing a sender and a second are one message; a mailbox is all mail sent or received."""
    recipients: dict[tuple[int, int], set[int]] = defaultdict(set)
    with gzip.open(path, "rt", encoding="ascii") as fh:
        for line in fh:
            src, dst, stamp = (int(x) for x in line.split())
            recipients[(src, stamp)].add(dst)
    mailboxes: dict[int, list[tuple[int, Audience]]] = defaultdict(list)
    for (src, stamp), dsts in recipients.items():
        audience = frozenset([src, *dsts])
        for person in audience:
            if audience - {person}:
                mailboxes[person].append((stamp, audience))
    units: dict[str, dict[str, object]] = {}
    for variant, min_others in (("main", 1), ("group_mail", 2)):
        scored: dict[str, dict[str, list[tuple[bool, float, int, int]]]] = {f"recent_k{k}": {} for k in WINDOW_SIZES}
        for person, msgs in mailboxes.items():
            msgs.sort(key=lambda m: m[0])
            chosen = [a for _, a in msgs if len(a - {person}) >= min_others]
            for k in WINDOW_SIZES:
                scored[f"recent_k{k}"][str(person)] = [
                    set_metrics(chosen[i : i + k], frozenset([person])) for i in range(0, len(chosen) - k + 1, k)
                ]
        units[variant] = {unit: summarize(rows) for unit, rows in scored.items()}
        if variant == "main":
            holders = {frozenset(map(str, [src, *dsts])) for (src, _), dsts in recipients.items()}
            errors = {u: shared_mail_error(scored[u], holders) for u in (f"recent_k{HEADLINE_K}",)}
    return {
        "archive_sha256": EU_SHA256,
        "n_messages": len(recipients),
        "n_mailboxes_total": len(mailboxes),
        "mean_audience": round(float(np.mean([len(d) + 1 for d in recipients.values()])), 3),
        "merge_by_audience": merge_by_audience(
            {str(p): [(t, a - {p}) for t, a in msgs] for p, msgs in mailboxes.items()}
        ),
        "shared_mail_error": errors,
        "units": units,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--enron", type=Path, required=True, help="path to enron_mail_20150507.tar.gz")
    ap.add_argument("--eu", type=Path, required=True, help="path to email-Eu-core-temporal.txt.gz")
    ap.add_argument(
        "--out", type=Path,
        default=Path(__file__).resolve().parent / "results" / "exp3_email_audience.json",
    )
    args = ap.parse_args()

    # Refuse to run on a different release, so the numbers always match the plan.
    for path, expected in ((args.enron, ENRON_SHA256), (args.eu, EU_SHA256)):
        actual = sha256_of(path)
        if actual != expected:
            raise SystemExit(f"{path.name}: SHA-256 {actual} does not match the planned archive {expected}")

    result = {
        "headline_k": HEADLINE_K,
        "min_sets_per_mailbox": MIN_SETS_PER_MAILBOX,
        "bootstrap": {"draws": BOOT_DRAWS, "seed": BOOT_SEED, "unit": "mailbox"},
        "enron": run_enron(args.enron),
        "eu_core": run_eu(args.eu),
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
