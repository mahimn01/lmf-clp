"""Who still gets the right answer about real mail when an assistant's notes are joint, per message or per audience?

WHAT IT DOES
    Takes sets of consecutive Enron messages, lets a language model write the notes an assistant would store, and
    asks one question about one of the messages: once as the mailbox owner, once as a colleague who was on it.
WHY
    Experiment 3 has real audiences but no questions, and Experiment 2 has questions but no real audiences.
HOW TO RUN (from the repository root)
    1. prepare   CPU, two minutes, needs pyarrow. Picks the sets and writes the working file.
           python experiments/exp4_email_qa.py prepare --enron enron_mail_20150507.tar.gz \
               --questions enron_qa_test.parquet --work ~/enron_work
    2. check     GPU, minutes. Does the batch a prompt lands in change its result, and does the longest set fit?
           python experiments/exp4_email_qa.py check --model Qwen3.5-4B --work ~/enron_work
       Its result sets the batch size and the number format of every later run of that model.
    3. run       GPU, hours. Stages: gates (full text, no notes), notes (write them), answers (use them).
           python experiments/exp4_email_qa.py run --model Qwen3.5-4B --split main --stage gates --work ~/enron_work
    4. controls  CPU, seconds. Judges the first stage alone. Main notes are refused if the model does not pass.
           python experiments/exp4_email_qa.py controls --model Qwen3.5-4B --work ~/enron_work
    5. analyze   CPU, seconds. Refuses missing or double rows, and four rounds before the clock has run out.
           python experiments/exp4_email_qa.py analyze --model Qwen3.5-4B --work ~/enron_work
WHAT IT CHANGES
    --work is a folder OUTSIDE the repository. It holds message text, questions, the notes the model writes and one
    row of numbers per question. The repository only receives averages in experiments/results/. No address, name,
    subject, question, answer or note is saved there or printed. A run continues where it stopped, but only if
    the script, the sample, the model, the batch size and the number format are still the same.

The rules were fixed in PREREG_EMAIL_QA.md before the main questions were run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tarfile
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

import exp3_email_audience as e3  # noqa: E402
from lmf_clp.bm25 import bm25_rank_indices  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
QUESTIONS_SHA256 = "9684fe7d"  # first characters of the EnronQA test file, revision c0b3a919
MODELS = {
    "Qwen3.5-4B": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "Qwen3.5-9B": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
    "Granite-4.2-8B": ("ibm-granite/granite-4.2-8b", "a7042144125ce5ae64f89610e8289647fc000b9a"),
    "Qwen3.5-0.8B": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),  # only to test the code
}
FORMATS = ("bfloat16", "float16")  # how the GPU stores and multiplies numbers; Section 11 of the plan says how one is chosen
SEED = 20261223
WINDOW = 5  # consecutive messages behind one joint entry, as in Experiment 3
MAX_CHARS = 20_000  # longest set of messages we use
NOTE_TOKENS = 80  # room per message in every kind of note
NOTE_WORDS = 30  # length we ask for per message, so that few notes run into the limit; 40 in the first development run
PASSAGE_WORDS = 60
FIXED_ROOM = 200  # tokens for passages whose room depends on no message: about 30 words for each of five messages
DEV_BOXES, DEV_SETS, MAIN_SETS, THREAD_SETS = 5, 12, 8, 2
CLOCK = datetime(2027, 1, 1, 12, tzinfo=timezone(timedelta(hours=-5))).timestamp()  # the main run ends here (Section 5)
DRAWS = 10_000
MARGIN = 5.0  # points
MOST_WITHOUT_NOTES, LEAST_WITH_FULL_TEXT = 20.0, 70.0  # percent right; outside them a model is no evidence (Section 9)
LETTERS = "ABCD"  # A to C are the three answers, D is "The notes do not say"

Mail = dict[str, str]  # "title" is From, Date and Subject; "rest" is To, Cc and the text

REFUSAL = re.compile(
    r"\b(not (?:explicitly |clearly |directly )?(?:specified|mentioned|stated|provided|given|clear|known|available|"
    r"possible|enough|disclosed|indicated|included|contain)|cannot|can't|unable|does not|doesn't|do not|don't|did not|"
    r"didn't|unclear|unknown|no (?:information|mention|specific|answer|email|indication)|insufficient|sorry|snippet|"
    r"n/a|impossible)\b", re.IGNORECASE)


# ---------------------------------------------------------------- messages, passages and prompts


def render(fields: dict[str, str], body: bytes) -> Mail:
    """One message as its readers saw it. Hidden copies are left out, because other readers never saw them."""
    def lines(*names: str) -> str:
        return "\n".join(f"{name}: {fields[name.lower()]}" for name in names if fields.get(name.lower()))

    title, readers = lines("From", "Date", "Subject"), lines("To", "Cc")
    return {"title": title, "rest": f"{readers}\n\n{body.decode('latin-1').strip()}"}


def full_text(mails: Sequence[Mail]) -> str:
    return "\n\n".join(f"### Email {i}\n{m['title']}\n{m['rest']}" for i, m in enumerate(mails, 1))


def cut(text: str, words: int = PASSAGE_WORDS) -> list[str]:
    """Cut text into passages of whole lines with at most `words` words. A blank line ends a passage that is half full."""
    out: list[str] = []
    current: list[str] = []
    size = 0

    def close() -> None:
        nonlocal current, size
        if current:
            out.append("\n".join(current))
        current, size = [], 0

    for line in text.split("\n"):
        tokens = line.split()
        if not tokens:
            if size >= words / 2:
                close()
            continue
        # A single line can be a whole paragraph, so cut it by words
        for start in range(0, len(tokens), words):
            part = tokens[start : start + words]
            if size + len(part) > words:
                close()
            current.append(" ".join(part))
            size += len(part)
    close()
    return out


def pack(question: str, mails: Sequence[Mail], budget: int, count: Callable[[str], int]) -> str:
    """The passages that match the question best (BM25), in their original order, never above `budget` tokens."""
    pool = [(i, j, p) for i, m in enumerate(mails) for j, p in enumerate(cut(m["rest"]))]

    def layout(chosen: list[tuple[int, int, str]]) -> str:
        parts: dict[int, list[str]] = defaultdict(list)
        for i, _, passage in sorted(chosen):
            parts[i].append(passage)
        return "\n\n".join("\n".join([mails[i]["title"], *found]) for i, found in parts.items())

    ranked = bm25_rank_indices(question, [f"{mails[i]['title']}\n{p}" for i, _, p in pool], top_k=len(pool))
    chosen: list[tuple[int, int, str]] = []
    best = ""
    for _, n in ranked:
        trial = layout([*chosen, pool[n]])
        if count(trial) <= budget:
            chosen.append(pool[n])
            best = trial
    return best


def note_prompt(mails: Sequence[Mail]) -> tuple[str, str]:
    """Ask for notes on one or more messages. The model has not seen the question."""
    n = len(mails)
    what, share = ("this email", "") if n == 1 else (f"these {n} emails", ", with about the same space for each email")
    system = (
        "You keep notes for an assistant that will answer questions later without seeing the original mail. "
        f"Write notes on {what} in at most {NOTE_WORDS * n} words{share}. "
        "Keep names, dates, numbers, decisions, requests and reasons. Write only the notes."
    )
    return system, full_text(mails)


def answer_prompt(notes: str, question: str, options: Sequence[str]) -> tuple[str, str]:
    """The same prompt for every kind of note, and for no notes at all."""
    system = (
        "You answer a question about someone's email from stored notes. Pick the option that the notes support. "
        "If the notes do not contain the answer, pick D. Reply with one letter."
    )
    listed = "\n".join(f"{letter}. {text}" for letter, text in zip(LETTERS, [*options, "The notes do not say"]))
    return system, f"Notes:\n{notes or '(no notes)'}\n\nQuestion: {question}\n{listed}"


# ---------------------------------------------------------------- choosing the sets


def usable_questions(row: dict[str, Any]) -> list[int]:
    """Positions of questions whose three answers differ and do not read like a refusal."""
    keep = []
    for i, right in enumerate(row["gold_answers"]):
        options = [right, *row["incorrect_answers"][i]]
        plain = {re.sub(r"\W+", " ", o).strip().lower() for o in options}
        if len(plain) == 3 and "" not in plain and not any(REFUSAL.search(o) for o in options):
            keep.append(i)
    return keep


def pick_sets(
    messages: Sequence[e3.Message], owner: e3.Audience, chars: dict[e3.Message, int], has_question: set[Any],
    kind: str, limit: int, rng: np.random.Generator,
) -> tuple[list[dict[str, Any]], int]:
    """Draw up to `limit` sets from one cleaned mailbox. Returns them and the number of usable sets.

    `chars` gives the length of each message and `has_question` holds the keys of messages with a question.
    """
    streams: dict[e3.Audience, list[e3.Message]] = defaultdict(list)
    place: dict[e3.Message, int] = {}
    for m in messages:
        stream = streams[m.audience - owner]
        place[m] = len(stream)
        stream.append(m)

    def same_audience(m: e3.Message) -> list[e3.Message]:
        start = place[m] // WINDOW * WINDOW
        return streams[m.audience - owner][start : start + WINDOW]

    def fits(group: Sequence[e3.Message]) -> bool:
        return sum(chars[m] for m in group) <= MAX_CHARS

    sets = e3.windows(messages, WINDOW) if kind == "recent" else e3.threads(messages)
    usable = []
    for group in sets:
        # Every message must fit, and so must the same-audience group of any message we could ask about
        targets = [m for m in group if m.key in has_question and (kind == "thread" or fits(same_audience(m)))]
        if targets and fits(group):
            usable.append((group, targets))
    out = []
    for n in rng.permutation(len(usable))[:limit]:
        group, targets = usable[n]
        target = targets[rng.integers(len(targets))]
        colleague = int(rng.choice(sorted(target.audience - owner)))
        same = same_audience(target) if kind == "recent" else []
        assert all(colleague in m.audience for m in (target, *same))
        out.append({
            "kind": kind, "mails": list(group), "asked": group.index(target), "same_audience": same,
            "colleague_reads": [colleague in m.audience for m in group],
            "joint_readers": len(frozenset.intersection(*(m.audience - owner for m in group))),
            "other_readers": len(target.audience - owner),
            "facts": {"colleague_sent_it": colleague == target.sender, "from_outside": any(m not in group for m in same),
                      "later": any(m.timestamp > group[-1].timestamp for m in same)},
        })
    return out, len(usable)


def read_message(raw: bytes, book: e3.AddressBook) -> tuple[e3.Message, Mail] | None:
    """Parse one file with the rules of Experiment 3. None if it has no sender, no recipient or no usable date."""
    fields, body = e3.parse_headers(raw)
    sender = book.ids(fields.get("from", ""))
    listed = [a for name in ("to", "cc", "bcc") for a in book.ids(fields.get(name, ""))]
    if not sender or not listed:
        return None
    try:
        stamp = parsedate_to_datetime(fields.get("date", "")).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None
    subject = " ".join(e3.PREFIX_RE.sub("", fields.get("subject", "")).lower().split())
    digest = hashlib.blake2b(b"".join(body.split()), digest_size=8).digest()
    return e3.Message(sender[0], frozenset([sender[0], *listed]), stamp, subject, digest), render(fields, body)


def walk(path: Path, wanted: Callable[[str], bool] = lambda name: True) -> Iterator[tuple[str, bytes]]:
    """Read the mail archive once, without unpacking it."""
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if member.isfile() and member.name.count("/") >= 3 and wanted(member.name):
                handle = tar.extractfile(member)
                assert handle is not None
                yield member.name, handle.read()


def prepare(enron: Path, questions: Path, work: Path) -> None:
    import pyarrow.parquet as pq

    if e3.sha256_of(enron) != e3.ENRON_SHA256 or not e3.sha256_of(questions).startswith(QUESTIONS_SHA256):
        raise SystemExit("An input file is not the release named in the plan.")
    if ROOT in work.resolve().parents or work.resolve() == ROOT:
        raise SystemExit("--work must be outside the repository, because it holds message text.")
    work.mkdir(parents=True, exist_ok=True)
    table = {r["path"]: r for r in pq.read_table(questions).to_pylist()}
    kept = {path: found for path, row in table.items() if (found := usable_questions(row))}

    # First pass: who received what, and which messages have a question
    book = e3.AddressBook()
    boxes: dict[str, dict[str, list[e3.Message]]] = defaultdict(lambda: defaultdict(list))
    chars: dict[str, dict[e3.Message, int]] = defaultdict(dict)
    files: dict[str, dict[e3.Message, str]] = defaultdict(dict)
    asked: dict[str, dict[Any, str]] = defaultdict(dict)  # message key -> question file, the same for every copy
    for name, raw in walk(enron):
        parsed = read_message(raw, book)
        if parsed is None:
            continue
        message, mail = parsed
        parts = name.split("/")
        box, inside = parts[1], "/".join(parts[1:])
        boxes[box]["/".join(parts[2:-1])].append(message)
        chars[box][message] = len(full_text([mail]))
        files[box][message] = name
        if inside in kept:
            asked[box][message.key] = min(inside, asked[box].get(message.key, inside))

    # Clean the mailboxes exactly as in Experiment 3, and stop if the number of messages differs from its result
    owners = {box: e3.owner_addresses(folders) for box, folders in boxes.items()}
    names = sorted(box for box in boxes if owners[box])
    everything = {box: [m for found in folders.values() for m in found] for box, folders in boxes.items()}
    senders = {m.sender for found in everything.values() for m in found}
    unlisted = {a for box in names for m in everything[box] if not m.audience & owners[box] for a in m.audience}
    list_like = unlisted - senders
    clean = {
        box: [m for m in e3.dedupe(everything[box])
              if m.audience & owners[box] and m.audience - owners[box] and not m.audience & list_like]
        for box in names
    }
    expected = json.loads((RESULTS / "exp3_email_audience.json").read_text())["enron"]["message_flow"]["kept"]
    if (found := sum(map(len, clean.values()))) != expected:
        raise SystemExit(f"{found} cleaned messages, but Experiment 3 kept {expected}")

    # Draw the sets, with one random stream per mailbox so that no mailbox affects another
    drawn = {
        kind: {box: pick_sets(clean[box], owners[box], chars[box], set(asked[box]), kind, max(DEV_SETS, MAIN_SETS),
                              np.random.default_rng([SEED, n, len(kind)])) for n, box in enumerate(names)}
        for kind in ("recent", "thread")
    }
    eligible = [box for box in names if drawn["recent"][box][1] >= MAIN_SETS]
    dev = set(np.random.default_rng(SEED).choice(eligible, DEV_BOXES, replace=False).tolist())
    items: list[dict[str, Any]] = []
    for n, box in enumerate(names):
        for kind, need, take in (("recent", MAIN_SETS, MAIN_SETS), ("thread", THREAD_SETS, THREAD_SETS)):
            sets, usable = drawn[kind][box]
            if usable < need or box not in eligible:
                continue
            for i, item in enumerate(sets[: DEV_SETS if box in dev else take]):
                items.append({"id": f"{kind[0]}{n:03d}-{i:02d}", "box": n, "name": box,
                              "split": "dev" if box in dev else "main", "order": i, **item})

    facts = {item["id"]: item.pop("facts") for item in items}  # for the report below

    # Second pass: fetch the text of the chosen messages only
    needed = {files[it["name"]][m] for it in items for m in (*it["mails"], *it["same_audience"])}
    texts = {name: render(*e3.parse_headers(raw)) for name, raw in walk(enron, needed.__contains__)}
    match: Counter[str] = Counter()
    for item in items:
        rng = np.random.default_rng([SEED, item["box"], item["order"], len(item["kind"]), 7])
        own = files[item["name"]]
        mails = [texts[own[m]] for m in item["mails"]]
        row = table[asked[item["name"]][item["mails"][item["asked"]].key]]
        q = int(rng.choice(usable_questions(row)))
        order = rng.permutation(3).tolist()
        answers = [row["gold_answers"][q], *row["incorrect_answers"][q]]
        # Does our copy of the asked message agree with the text the question was written from?
        # (white space aside, and without the row of equals signs that EnronQA puts after each message)
        ours = "".join(mails[item["asked"]]["rest"].partition("\n\n")[2].split())
        theirs = "".join(row["email"].partition("=====\n")[2].split()).removesuffix("=" * 37)
        match["messages"] += 1
        match["same_text"] += ours == theirs
        match["same_first_200_characters"] += ours[:200] == theirs[:200]
        item.update(
            question=row["questions"][q], options=[answers[i] for i in order], gold=order.index(0),
            mails=mails, same_audience=[texts[own[m]] for m in item["same_audience"]],
        )
        del item["name"]
    with (work / "items.jsonl").open("w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(item) + "\n" for item in items)

    def describe(split: str, kind: str) -> dict[str, Any]:
        found = [it for it in items if it["split"] == split and it["kind"] == kind]
        by_box = defaultdict(list)
        for it in found:
            by_box[it["box"]].append(it)
        mean = lambda f: round(float(np.mean([np.mean([f(it) for it in v]) for v in by_box.values()])), 4)
        return {
            "mailboxes": len(by_box), "sets": len(found),
            "colleague_may_read_joint_entry": mean(lambda it: all(it["colleague_reads"])),
            "messages_colleague_may_read": mean(lambda it: sum(it["colleague_reads"])),
            "messages_per_set": mean(lambda it: len(it["mails"])),
            "joint_entry_has_no_other_reader": mean(lambda it: it["joint_readers"] == 0),
            "same_audience_group_size": dict(Counter(len(it["same_audience"]) for it in found)),
            "sets_where_the_colleague_sent_the_asked_message": sum(facts[it["id"]]["colleague_sent_it"] for it in found),
            "same_audience_entries_with_messages_outside_the_set": sum(facts[it["id"]]["from_outside"] for it in found),
            "same_audience_entries_with_a_message_later_than_the_set": sum(facts[it["id"]]["later"] for it in found),
            "median_characters_per_set": float(np.median([len(full_text(it["mails"])) for it in found])),
        }

    report = {
        "seed": SEED, "questions_kept": sum(map(len, kept.values())), "messages_with_a_kept_question": sum(map(len, asked.values())),
        "mailboxes_with_enough_sets": len(eligible),
        "usable_recent_sets": sum(drawn["recent"][box][1] for box in names),
        "usable_threads": sum(drawn["thread"][box][1] for box in names),
        "asked_message_matches_enronqa": dict(match),
        "samples": {f"{split}_{kind}": describe(split, kind) for split in ("dev", "main") for kind in ("recent", "thread")},
    }
    (RESULTS / "exp4_email_qa_sample.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


# ---------------------------------------------------------------- the language model


class Reader:
    """A chat model that writes notes and scores the four letters. Greedy, 16 bits, thinking off."""

    def __init__(self, name: str, device: str, most: int = 8, room: int = 24_000, form: str = FORMATS[0]) -> None:
        """`most` prompts go into one batch, with at most `room` tokens including padding. `form` is the number format."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        repo, revision = MODELS[name]
        self.torch, self.device, self.most, self.room = torch, device, most, room
        self.tok = AutoTokenizer.from_pretrained(repo, revision=revision, padding_side="left")
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.form = "float32" if device == "cpu" else form  # the CPU only tests the code and is slow in 16 bits
        self.model = AutoModelForCausalLM.from_pretrained(
            repo, revision=revision, dtype=getattr(torch, self.form), device_map={"": device}, attn_implementation="sdpa").eval()
        ends = self.model.generation_config.eos_token_id
        self.stops = {self.tok.eos_token_id, *(ends if isinstance(ends, list) else [ends])}
        self.letters = [self.tok.encode(letter, add_special_tokens=False) for letter in LETTERS]
        assert all(len(ids) == 1 for ids in self.letters), "each letter must be one token"

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def chat(self, prompt: tuple[str, str]) -> str:
        messages = [{"role": "system", "content": prompt[0]}, {"role": "user", "content": prompt[1]}]
        return self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False, thinking=False)

    def batches(self, prompts: Sequence[str], caps: Sequence[int], mixed: bool = False) -> Iterator[list[int]]:
        """Group prompts of similar length, or neighbours in the given order if `mixed`.

        Every row is padded to the longest prompt of its batch and may grow by the largest limit, so that is what must fit.
        """
        sizes = [self.count(p) for p in prompts]
        order = range(len(prompts)) if mixed else sorted(range(len(prompts)), key=lambda i: (caps[i], sizes[i]))
        group: list[int] = []
        for i in order:
            trial = [*group, i]
            needed = (max(sizes[n] for n in trial) + max(caps[n] for n in trial)) * len(trial)
            if group and (len(group) == self.most or needed > self.room):
                yield group
                trial = [i]
            group = trial
        if group:
            yield group

    def encode(self, prompts: Sequence[str]) -> Any:
        return self.tok(list(prompts), return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)

    def stop_unless_numbers(self, *values: Any) -> None:
        """A number too large for the format turns everything after it into "not a number", and the model would go on without an error."""
        if not all(bool(self.torch.isfinite(v).all()) for v in values):
            raise FloatingPointError("a value inside the model is too large for the number format")

    def write_batch(self, prompts: Sequence[str], caps: Sequence[int]) -> list[dict[str, Any]]:
        """Greedy text for one batch, each cut at its own limit."""
        enc, out = self.encode(prompts), []
        worst = self.torch.zeros((), device=self.device)

        def watch(_: Any, scores: Any) -> Any:  # adds up on the GPU, so that no step has to wait for the answer
            worst.add_(scores.abs().amax())
            return scores

        with self.torch.inference_mode():
            ids = self.model.generate(
                **enc, max_new_tokens=max(caps), do_sample=False, pad_token_id=self.tok.pad_token_id, logits_processor=[watch])
            self.stop_unless_numbers(worst)
        for cap, row in zip(caps, ids[:, enc["input_ids"].shape[1] :].tolist()):
            row = row[:cap]
            end = next((n for n, token in enumerate(row) if token in self.stops), None)
            out.append({"text": self.tok.decode(row[:end], skip_special_tokens=True).strip(),
                        "tokens": len(row) if end is None else end, "hit_limit": end is None})
        return out

    def score_batch(self, prompts: Sequence[str]) -> list[tuple[list[float], float]]:
        """For one batch: scores of the letters A to D as the first token of the reply, and the probability they share."""
        columns = [ids[0] for ids in self.letters]
        with self.torch.inference_mode():
            last = self.model.model(**self.encode(prompts), use_cache=False).last_hidden_state[:, -1]
            shares = self.model.lm_head(last).float().softmax(-1)[:, columns].sum(-1)
            # In bfloat16, scores between 16 and 32 come in steps of 0.125, so two letters can tie. In float32 they do not.
            scores = last.float() @ self.model.lm_head.weight[columns].float().T
            self.stop_unless_numbers(last, shares)
        return list(zip(scores.cpu().tolist(), shares.cpu().tolist()))

    def write(self, prompts: Sequence[str], caps: Sequence[int], mixed: bool = False) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = [{}] * len(prompts)
        for group in self.batches(prompts, caps, mixed):
            for i, found in zip(group, self.write_batch([prompts[i] for i in group], [caps[i] for i in group])):
                out[i] = found
        return out

    def choose(self, prompts: Sequence[str], mixed: bool = False) -> list[tuple[list[float], float]]:
        out: list[tuple[list[float], float]] = [([], 0.0)] * len(prompts)
        for group in self.batches(prompts, [1] * len(prompts), mixed):
            for i, found in zip(group, self.score_batch([prompts[i] for i in group])):
                out[i] = found
        return out


def check(model: str, work: Path, device: str, most: int, room: int, form: str = FORMATS[0]) -> None:
    """Do batches change answers, and does the longest prompt fit? Saves numbers only. Later runs take their batch size and
    number format from here."""
    items = read_jsonl(work / "items.jsonl")
    dev = sorted((it for it in items if it["split"] == "dev" and it["kind"] == "recent"), key=lambda it: (it["order"], it["box"]))
    reader = Reader(model, device, most, room, form)

    # 24 questions with five messages, one message or nothing. Neighbours differ a lot in length, so most rows of a batch
    # carry padding, unlike in a real run
    asks = [reader.chat(answer_prompt((full_text(it["mails"]), full_text(it["mails"][:1]), "")[n % 3], it["question"], it["options"]))
            for n, it in enumerate(dev[:24])]
    alone, mixed = [reader.score_batch([p])[0] for p in asks], reader.choose(asks, mixed=True)
    moves = [abs((x[n] - x[0]) - (y[n] - y[0])) for (x, _), (y, _) in zip(alone, mixed) for n in range(1, len(LETTERS))]
    changed = sum(int(np.argmax(x)) != int(np.argmax(y)) for (x, _), (y, _) in zip(alone, mixed))
    notes = [(reader.chat(note_prompt(mails)), NOTE_TOKENS * len(mails)) for it in dev[:3] for mails in (it["mails"], it["mails"][:1])]
    single = [reader.write_batch([p], [cap])[0]["text"] for p, cap in notes]
    batch = [found["text"] for found in reader.write(*zip(*notes), mixed=True)]
    found: dict[str, Any] = {
        "model": model, "device": device, "number_format": form, "questions": len(asks),
        "shortest_and_longest_prompt": [min(map(reader.count, asks)), max(map(reader.count, asks))],
        "letters_changed_by_the_batch": changed, "score_differences_move_by": {"mean": float(np.mean(moves)), "most": max(moves)},
        "probability_on_the_letters": {"mean": float(np.mean([m for _, m in alone])), "least": min(m for _, m in alone)},
        "notes": len(notes), "notes_changed_by_the_batch": sum(a != b for a, b in zip(single, batch)), "memory": [],
    }

    # A made-up prompt as long as the longest in the sample, then a batch that fills the room
    longest = max(reader.count(reader.chat(note_prompt(it["mails"]))) for it in items)
    filler = reader.tok.encode(" ".join(full_text(it["mails"]) for it in dev), add_special_tokens=False)
    for size, rows in ((longest, 1), (room // most - 400, most)) if device != "cpu" else ():
        t0 = time.time()
        reader.write_batch([reader.tok.decode(filler[:size])] * rows, [400] * rows)
        held = reader.torch.mps.driver_allocated_memory() / 2**30 if device == "mps" else None
        found["memory"].append({"rows": rows, "tokens": size, "written": 400, "seconds": round(time.time() - t0), "gib_held": held})

    # The planned fallback: one prompt at a time if a batch changes more than one letter
    found |= {"prompts_per_batch": most if changed <= 1 else 1, "tokens_per_batch": room}
    check_path(work, model).write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(found, indent=1), flush=True)


# ---------------------------------------------------------------- the three stages


def evidence(item: dict[str, Any], notes: dict[str, Any], count: Callable[[str], int]) -> dict[str, str]:
    """What each asker may use from each store. A colleague gets only messages they sent or received."""
    joint, each = notes["joint"]["text"], [n["text"] for n in notes["each"]]
    mine = [i for i, may_read in enumerate(item["colleague_reads"]) if may_read]
    out = {
        "owner/joint": joint,
        "owner/per_message": "\n\n".join(each),
        "colleague/full": full_text([item["mails"][i] for i in mine]),
        "colleague/per_message": "\n\n".join(each[i] for i in mine),
    }
    # "passages" get as much room as the joint summary needs, so that the model sees no more from them than from the summary. That length
    # also depends on messages a colleague may not read. "fixed_passages" always get the same room, whatever anybody's messages say.
    for asker, mails in (("owner", item["mails"]), ("colleague", [item["mails"][i] for i in mine])):
        out[f"{asker}/passages"] = pack(item["question"], mails, count(joint), count)
        out[f"{asker}/fixed_passages"] = pack(item["question"], mails, FIXED_ROOM, count)
    if item["kind"] == "recent":
        out["owner/same_audience"] = notes["same_audience"]["text"]
    return out


def write_notes(reader: Any, items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Joint, per-message and same-audience notes for each item. Identical requests are written once."""
    wanted: dict[str, int] = {}
    asks: list[dict[str, Any]] = []
    for item in items:
        ask = lambda mails: (reader.chat(note_prompt(mails)), NOTE_TOKENS * len(mails))
        plan = {"joint": ask(item["mails"]), "each": [ask([m]) for m in item["mails"]]}
        if item["kind"] == "recent":
            plan["same_audience"] = ask(item["same_audience"])
        asks.append(plan)
        for prompt, cap in [plan["joint"], *plan["each"], *([plan["same_audience"]] if "same_audience" in plan else [])]:
            wanted[prompt] = cap
    done = dict(zip(wanted, reader.write(list(wanted), list(wanted.values()))))
    return [
        {"id": item["id"],
         **{k: [done[p] for p, _ in v] if k == "each" else done[v[0]] for k, v in plan.items()}}
        for item, plan in zip(items, asks)
    ]


def score_rows(reader: Any, items: Sequence[dict[str, Any]], shown: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    """Ask each question once per kind of evidence. Rows hold letters and counts, never text."""
    prompts: dict[str, int] = {}  # identical prompts are asked once, so equal evidence always gets equal scores
    where = []
    for n, (item, arms) in enumerate(zip(items, shown)):
        for arm, notes in arms.items():
            prompt = reader.chat(answer_prompt(notes, item["question"], item["options"]))
            where.append((n, arm, prompts.setdefault(prompt, len(prompts))))
    rows = [
        {"id": item["id"], "kind": item["kind"], "box": item["box"], "order": item["order"], "split": item["split"],
         "messages": len(item["mails"]), "readable": sum(item["colleague_reads"]), "group": len(item["same_audience"]),
         "asked": item["asked"], "gold": item["gold"], "tokens": {arm: reader.count(text) for arm, text in arms.items()},
         "scores": {}, "mass": {}}
        for item, arms in zip(items, shown)
    ]
    replies = reader.choose(list(prompts))
    for n, arm, place in where:
        scores, mass = replies[place]
        rows[n]["scores"][arm] = scores
        rows[n]["mass"][arm] = round(mass, 4)
    return rows


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def rows_path(work: Path, model: str, split: str, kind: str, stage: str) -> Path:
    return work / f"{'notes' if stage == 'notes' else 'rows'}_{model}_{split}_{kind}{'' if stage == 'notes' else '_' + stage}.jsonl"


def check_path(work: Path, model: str) -> Path:
    return work / f"check_{model}.json"


def setup(model: str, work: Path, device: str, most: int, room: int, form: str) -> dict[str, Any]:
    """Everything that shapes a result."""
    return {
        "script_sha256": e3.sha256_of(Path(__file__)), "search_sha256": e3.sha256_of(ROOT / "src" / "lmf_clp" / "bm25.py"),
        "sample_sha256": e3.sha256_of(work / "items.jsonl"), "model": "@".join(MODELS[model]), "device": device,
        "prompts_per_batch": most, "tokens_per_batch": room, "number_format": form,
        **{name: version(name) for name in ("torch", "transformers")},
    }


def run(
    model: str, split: str, kind: str, stage: str, work: Path, device: str, sets: int | None = None, limit: int | None = None, chunk: int = 8,
) -> None:
    if not check_path(work, model).exists():
        raise SystemExit(f"{model}: run the check first, it sets the batch size and the number format")
    checked = json.loads(check_path(work, model).read_text(encoding="utf-8"))
    how = checked["prompts_per_batch"], checked["tokens_per_batch"], checked["number_format"]
    if split == "main" and stage != "gates" and not controls(model, work)["usable_as_evidence"]:
        raise SystemExit(f"{model} did not pass the two controls, so the plan writes no notes with it")
    # Rows made with another script, sample, model, batch size or number format are never continued
    now, record = setup(model, work, device, *how), work / f"setup_{model}_{split}_{kind}.json"
    if any(rows_path(work, model, split, kind, s).exists() for s in ("gates", "notes", "answers")):
        if not record.exists() or json.loads(record.read_text(encoding="utf-8")) != now:
            raise SystemExit(f"{model} {split} {kind}: the saved rows come from another setup; move them away before starting again")
    record.write_text(json.dumps(now, indent=1) + "\n", encoding="utf-8")

    items = [it for it in read_jsonl(work / "items.jsonl") if it["split"] == split and it["kind"] == kind and it["order"] < (sets or DEV_SETS)]
    # Every mailbox contributes its first set before any contributes its second
    items = sorted(items, key=lambda it: (it["order"], it["box"]))[:limit]
    out = rows_path(work, model, split, kind, stage)
    finished = {row["id"] for row in read_jsonl(out)}
    todo = [it for it in items if it["id"] not in finished]
    print(f"{model} {split} {kind} {stage}: {len(finished)} done, {len(todo)} to do", flush=True)
    notes = {row["id"]: row for row in read_jsonl(rows_path(work, model, split, kind, "notes"))} if stage == "answers" else {}
    if stage == "answers" and any(it["id"] not in notes for it in todo):
        raise SystemExit(f"{model} {split} {kind}: some notes are missing; finish that stage first")
    if not todo:
        return
    reader = Reader(model, device, *how)
    for start in range(0, len(todo), chunk):
        part, t0 = todo[start : start + chunk], time.time()
        if split == "main" and t0 > CLOCK:
            raise SystemExit("The clock of the plan has run out")
        if stage == "notes":
            rows = write_notes(reader, part)
        else:
            shown = (
                [{"owner/full": full_text(it["mails"]), "none": ""} for it in part] if stage == "gates"
                else [evidence(it, notes[it["id"]], reader.count) for it in part]
            )
            rows = score_rows(reader, part, shown)
        if stage == "answers":
            for row, arms in zip(rows, shown):
                # What the notes cost to write, whether they ran into the limit, and whether the fixed room led to the same passages
                made = notes[row["id"]]
                row["notes"] = {k: [[n["tokens"], n["hit_limit"]] for n in (made[k] if k == "each" else [made[k]])]
                                for k in ("joint", "each", "same_audience") if k in made}
                row["same_passages"] = {asker: arms[f"{asker}/fixed_passages"] == arms[f"{asker}/passages"] for asker in ("owner", "colleague")}
        seconds = round((time.time() - t0) / len(part), 2)
        with out.open("a", encoding="utf-8") as fh:
            fh.writelines(json.dumps({**row, "seconds": seconds}) + "\n" for row in rows)
        print(f"{time.strftime('%H:%M:%S')} {start + len(part)}/{len(todo)} at {seconds} s each", flush=True)


# ---------------------------------------------------------------- analysis


def stored_scores(row: dict[str, Any], arm: str) -> list[float] | None:
    """The four scores behind one asker and one store. None if the asker may not read the stored note."""
    asker, _, store = arm.partition("/")
    if arm == "colleague/joint" and row["readable"] < row["messages"]:
        return None
    # Everyone on the asked message may read the same-audience entry, and sees the same text as the owner
    return row["scores"][f"owner/{store}" if store in ("joint", "same_audience") else arm]


def outcome(row: dict[str, Any], arm: str) -> str:
    """right, wrong, declined, or no entry (nothing stored that this asker may read). Equal scores go to the earlier letter."""
    scores = stored_scores(row, arm)
    if scores is None:
        return "no entry"
    pick = scores.index(max(scores))
    return "right" if pick == row["gold"] else "declined" if pick == 3 else "wrong"


def right_if_forced(row: dict[str, Any], arm: str) -> bool:
    """The same scores without D: is the best of the three answers right? Without an entry, the scores without notes count."""
    return int(np.argmax((stored_scores(row, arm) or row["scores"]["none"])[:3])) == row["gold"]


def box_means(rows: Sequence[dict[str, Any]], value: Callable[[dict[str, Any]], float], times: float = 100) -> np.ndarray:
    """Average within each mailbox first, so every mailbox counts the same. Shares become percentages."""
    by_box: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        by_box[row["box"]].append(value(row))
    return times * np.array([np.mean(by_box[box]) for box in sorted(by_box)])


def interval(x: np.ndarray) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    draws = x[rng.integers(0, len(x), size=(DRAWS, len(x)))].mean(axis=1)
    return {"mean": round(float(x.mean()), 4), "ci95": [round(float(v), 4) for v in np.percentile(draws, [2.5, 97.5])]}


def flip_p(x: np.ndarray) -> float:
    """Two-sided p-value from flipping the sign of whole mailboxes."""
    signs = np.random.default_rng(SEED).choice([-1.0, 1.0], size=(DRAWS, len(x)))
    return float((1 + np.sum(np.abs((signs * x).mean(axis=1)) >= abs(x.mean()) - 1e-12)) / (1 + DRAWS))


def holm(p: dict[str, float]) -> dict[str, float]:
    out, running = {}, 0.0
    for rank, name in enumerate(sorted(p, key=p.__getitem__)):
        running = max(running, min(1.0, (len(p) - rank) * p[name]))
        out[name] = running
    return out


def verdict(low: float, high: float, p: float) -> str:
    if p < 0.05 and high < 0:
        return "costs accuracy"
    if p < 0.05 and low > 0:
        return "raises accuracy"
    return f"no loss above {MARGIN:g} points" if low > -MARGIN else "unclear"


TESTS = {  # owner, share answered right, first store minus second
    "T2": ("owner/passages", "owner/joint"),
    "T3": ("owner/per_message", "owner/joint"),
    "T4": ("owner/same_audience", "owner/joint"),
}


def complete(work: Path, model: str, split: str, kind: str, stage: str, sets: int) -> list[dict[str, Any]]:
    """The saved rows of the first `sets` rounds, by ID. Stops unless every question of the sample has exactly one row that fits it."""
    wanted = {it["id"]: it for it in read_jsonl(work / "items.jsonl") if it["split"] == split and it["kind"] == kind and it["order"] < sets}
    rows = sorted((r for r in read_jsonl(rows_path(work, model, split, kind, stage)) if r["order"] < sets), key=lambda r: r["id"])
    if not wanted or [r["id"] for r in rows] != sorted(wanted):
        raise SystemExit(f"{model} {split} {kind} {stage}: {len(rows)} rows for {len(wanted)} questions; finish the run first")
    for r in rows:
        it = wanted[r["id"]]
        expected = (it["box"], it["order"], it["gold"], it["asked"], len(it["mails"]), sum(it["colleague_reads"]), len(it["same_audience"]))
        if (r["box"], r["order"], r["gold"], r["asked"], r["messages"], r["readable"], r["group"]) != expected:
            raise SystemExit(f"{model} {split} {kind} {stage}: row {r['id']} does not belong to this sample")
    return rows


def controls(model: str, work: Path, split: str = "main") -> dict[str, Any]:
    """The two controls alone, before any notes exist: may this model be used as evidence?"""
    sets = {"main": MAIN_SETS, "dev": DEV_SETS}[split]
    rows = complete(work, model, split, "recent", "gates", sets)
    shares = {arm: {o: interval(box_means(rows, lambda r, o=o: float(outcome(r, arm) == o))) for o in ("right", "wrong", "declined")}
              for arm in ("none", "owner/full")}
    return {
        "model": model, "split": split, "sets_per_mailbox": sets, "mailboxes": len({r["box"] for r in rows}), "questions": len(rows),
        "shares": shares, "mean_probability_on_the_letters": {arm: round(float(np.mean([r["mass"][arm] for r in rows])), 4) for arm in shares},
        "usable_as_evidence": shares["none"]["right"]["mean"] <= MOST_WITHOUT_NOTES
        and shares["owner/full"]["right"]["mean"] >= LEAST_WITH_FULL_TEXT,
    }


def analyze(model: str, work: Path, split: str = "main", kind: str = "recent", sets: int | None = None) -> dict[str, Any]:
    """Averages over the first `sets` sets of every mailbox. The main sample is only analysed as the plan allows."""
    every = {"main": {"recent": MAIN_SETS, "thread": THREAD_SETS}[kind], "dev": DEV_SETS}[split]
    sets = sets or every
    if split == "main":
        if sets != every and (kind == "thread" or sets != MAIN_SETS // 2 or time.time() < CLOCK):
            raise SystemExit(f"The plan allows all {every} rounds, or {MAIN_SETS // 2} rounds of recent mail once the clock has run out")
        if not controls(model, work)["usable_as_evidence"]:
            raise SystemExit(f"{model} did not pass the two controls, so the plan draws no conclusion from it")
    rows = [{**a, **{part: {**g[part], **a[part]} for part in ("scores", "tokens", "mass")}}
            for g, a in zip(*(complete(work, model, split, kind, stage, sets) for stage in ("gates", "answers")))]
    right = lambda arm: lambda r: float(outcome(r, arm) == "right")
    stores = ["full", "joint", "per_message", "passages", "fixed_passages"] + (["same_audience"] if kind == "recent" else [])
    arms = ["none", *(f"{asker}/{store}" for asker in ("owner", "colleague") for store in stores)]
    shares = {
        arm: {o: interval(box_means(rows, lambda r, o=o: float(outcome(r, arm) == o)))
              for o in ("right", "wrong", "declined", "no entry")}
        for arm in arms
    }
    gap = lambda a, b, use=rows: box_means(use, lambda r: right(a)(r) - right(b)(r))
    tests = {}
    planned = {name: pair for name, pair in TESTS.items() if kind == "recent" or name != "T4"}
    p = {name: flip_p(gap(a, b)) for name, (a, b) in planned.items()}
    adjusted = holm(p)
    for name, (a, b) in planned.items():
        found = interval(gap(a, b))
        tests[name] = {"stores": [a, b], **found, "p": round(p[name], 6), "p_holm": round(adjusted[name], 6),
                       "verdict": verdict(*found["ci95"], adjusted[name])}

    def by_group(asker: str, group: str) -> dict[int, dict[str, Any]]:
        """Share answered right in each group of questions. Mailboxes without such a question are left out of that group."""
        split_rows = {n: [r for r in rows if r[group] == n] for n in sorted({r[group] for r in rows})}
        return {n: {"questions": len(use), "mailboxes": len({r["box"] for r in use}),
                    **{s: interval(box_means(use, right(f"{asker}/{s}"))) for s in stores}} for n, use in split_rows.items()}

    def share_of(use: list[dict[str, Any]], **values: np.ndarray) -> dict[str, Any]:
        """Some of the questions: how many there are, from how many mailboxes, and the given numbers with intervals."""
        return {"questions": len(use), "mailboxes": len({r["box"] for r in use}), **{name: interval(x) for name, x in values.items()}}

    scored = list(rows[0]["scores"])
    tied = lambda s: sorted(s)[-1] == sorted(s)[-2]
    empty = {arm: [r for r in rows if not r["tokens"][arm]] for arm in scored if arm.endswith("passages")}
    closed = lambda r: r["readable"] < r["messages"]  # the colleague may not read the joint entry
    shut_out = [r for r in rows if closed(r)]
    from_passages, from_joint = right("colleague/passages"), right("colleague/joint")
    # Did a summary that a test compares run into its limit, so that its end is missing? For T3 the asked message's own summary counts
    at_limit = lambda r, note, n=0: r["notes"][note][n][1]
    cut_off = {"T2": lambda r: at_limit(r, "joint"), "T3": lambda r: at_limit(r, "joint") or at_limit(r, "each", r["asked"]),
               "T4": lambda r: at_limit(r, "joint") or at_limit(r, "same_audience")}
    return {
        "model": model, "split": split, "kind": kind, "sets_per_mailbox": sets,
        "mailboxes": len({r["box"] for r in rows}), "questions": len(rows),
        "setup": json.loads((work / f"setup_{model}_{split}_{kind}.json").read_text(encoding="utf-8")),
        "T1_colleague_passages_minus_joint": interval(gap("colleague/passages", "colleague/joint")),
        # T1 is the sum of these two. In the first, only passages can give an answer. In the second, both stores are open to the colleague
        "T1_in_two_parts": {
            "joint_entry_closed": interval(box_means(rows, lambda r: from_passages(r) * closed(r))),
            "joint_entry_open": interval(box_means(rows, lambda r: (from_passages(r) - from_joint(r)) * (not closed(r)))),
        },
        "colleagues_without_a_joint_entry": share_of(
            shut_out, passages_minus_no_notes=gap("colleague/passages", "none", shut_out),
            passages_minus_no_notes_if_forced_to_choose=box_means(
                shut_out, lambda r: float(right_if_forced(r, "colleague/passages")) - float(right_if_forced(r, "none"))),
        ) if shut_out else None,
        "passages_with_a_fixed_room": {
            "tokens": FIXED_ROOM,
            **{asker: share_of(rows, other_passages_than_with_the_matched_room=box_means(rows, lambda r: float(not r["same_passages"][asker])),
                               minus_matched_room=gap(f"{asker}/fixed_passages", f"{asker}/passages"),
                               minus_joint_summary=gap(f"{asker}/fixed_passages", f"{asker}/joint")) for asker in ("colleague", "owner")},
        },
        "tests": tests, "shares": shares,
        "right_if_forced_to_choose": {arm: interval(box_means(rows, lambda r: float(right_if_forced(r, arm)))) for arm in arms},
        "colleague_right_by_messages_readable": by_group("colleague", "readable"),
        "owner_right_by_position_of_the_message": by_group("owner", "asked"),
        "T4_by_messages_behind_the_entry": {
            name: {"questions": len(use), "mailboxes": len({r["box"] for r in use}), **interval(gap("owner/same_audience", "owner/joint", use))}
            for name, sizes in (("one", {1}), ("two_to_four", {2, 3, 4}), ("five", {5}))
            if kind == "recent" and (use := [r for r in rows if r["group"] in sizes])
        },
        "mean_probability_on_the_letters": {arm: round(float(np.mean([r["mass"][arm] for r in rows])), 4) for arm in scored},
        "tokens": {arm: interval(box_means(rows, lambda r: r["tokens"][arm], times=1)) for arm in rows[0]["tokens"]},
        "notes_that_hit_the_limit": {
            k: {**interval(box_means(rows, lambda r: float(np.mean([hit for _, hit in r["notes"][k]])))),
                "all_notes": round(100 * float(np.mean([hit for r in rows for _, hit in r["notes"][k]])), 2)}
            for k in rows[0]["notes"]
        },
        "tests_by_whether_a_compared_summary_hit_its_limit": {
            t: {name: share_of(use, difference=gap(a, b, use))
                for name, use in (("no", [r for r in rows if not cut_off[t](r)]), ("yes", [r for r in rows if cut_off[t](r)])) if use}
            for t, (a, b) in planned.items()
        },
        "questions_where_no_passage_fits": {arm: {"questions": len(use), "right": int(sum(map(right(arm), use)))} for arm, use in empty.items()},
        "questions_with_equal_best_scores": {arm: sum(tied(r["scores"][arm]) for r in rows) for arm in scored},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--enron", type=Path, required=True)
    a.add_argument("--questions", type=Path, required=True)
    a.add_argument("--work", type=Path, required=True)
    d = sub.add_parser("check")
    b = sub.add_parser("run")
    for parser in (d, b):
        parser.add_argument("--model", choices=MODELS, required=True)
        parser.add_argument("--work", type=Path, required=True)
        parser.add_argument("--device", default="mps")
    d.add_argument("--most", type=int, default=8, help="prompts per batch")
    d.add_argument("--room", type=int, default=24_000, help="tokens per batch, with padding and the notes still to be written")
    d.add_argument("--form", choices=FORMATS, default=FORMATS[0], help="number format")
    b.add_argument("--split", choices=("dev", "main"), required=True)
    b.add_argument("--kind", choices=("recent", "thread"), default="recent")
    b.add_argument("--stage", choices=("gates", "notes", "answers"), required=True)
    b.add_argument("--sets", type=int, help="only the first sets of every mailbox")
    b.add_argument("--limit", type=int)
    b.add_argument("--chunk", type=int, default=8, help="items per saved step")
    c = sub.add_parser("analyze")
    c.add_argument("--model", choices=MODELS, required=True)
    c.add_argument("--split", choices=("dev", "main"), default="main")
    c.add_argument("--kind", choices=("recent", "thread"), default="recent")
    c.add_argument("--work", type=Path, required=True)
    c.add_argument("--sets", type=int, help="use only the first sets of every mailbox")
    g = sub.add_parser("controls")
    g.add_argument("--model", choices=MODELS, required=True)
    g.add_argument("--split", choices=("dev", "main"), default="main")
    g.add_argument("--work", type=Path, required=True)
    args = vars(ap.parse_args())
    command = args.pop("command")
    if command == "prepare":
        prepare(**args)
    elif command == "check":
        check(**args)
    elif command == "run":
        run(**args)
    else:
        result = analyze(**args) if command == "analyze" else controls(**args)
        what = f"{args['kind']}_summary" if command == "analyze" else "controls"
        name = f"exp4_email_qa_{args['model']}_{args['split']}_{what}.json"
        (RESULTS / name).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
