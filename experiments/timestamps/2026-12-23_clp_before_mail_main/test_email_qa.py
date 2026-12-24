"""Checks for experiments/exp4_email_qa.py with made-up mail and a stand-in for the language model."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import exp3_email_audience as e3
import exp4_email_qa as e4
import exp4b_number_format as e4b

DAY = 24 * 3600


def words(text: str) -> int:
    return len(text.split())


def mail(i: int, text: str) -> e4.Mail:
    return {"title": f"From: p{i}\nDate: day {i}\nSubject: topic {i}", "rest": f"To: q{i}\n\n{text}"}


def message(i: int, audience: set[int], subject: str = "budget") -> e3.Message:
    return e3.Message(min(audience), frozenset(audience), i * DAY, subject, str(i).encode())


class StandIn:
    """Writes fixed notes and always scores one letter highest, so every expected number is known."""

    def __init__(self, letter: str = "A") -> None:
        self.letter, self.seen = letter, []

    count = staticmethod(words)

    def chat(self, prompt: tuple[str, str]) -> str:
        return prompt[0] + "\n" + prompt[1]

    def write(self, prompts: list[str], caps: list[int]) -> list[dict[str, Any]]:
        self.seen += prompts
        return [{"text": f"note {n} " + "w " * 20, "tokens": 22, "hit_limit": cap == 80} for n, cap in enumerate(caps)]

    def choose(self, prompts: list[str]) -> list[tuple[list[float], float]]:
        self.asked = list(prompts)
        return [([float(letter == self.letter) for letter in e4.LETTERS], 0.9) for _ in prompts]


def save(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def save_sample(work: Path, rows: list[dict[str, Any]]) -> None:
    """The working file that made-up result rows would belong to."""
    save(work / "items.jsonl", [
        {**{k: r[k] for k in ("id", "split", "kind", "box", "order", "gold", "asked")}, "mails": [{}] * r["messages"],
         "colleague_reads": [n < r["readable"] for n in range(r["messages"])], "same_audience": [{}] * r["group"]} for r in rows])


def item(reads: list[bool], kind: str = "recent", gold: int = 0) -> dict[str, Any]:
    mails = [mail(i, f"SECRET{i} the price is {i} dollars") for i in range(len(reads))]
    return {"id": "r000-00", "kind": kind, "box": 0, "order": 0, "split": "main", "mails": mails, "asked": 0,
            "same_audience": mails[:2] if kind == "recent" else [], "colleague_reads": reads, "gold": gold,
            "question": "What is the price in topic 0?", "options": ["one", "two", "three"]}


def test_hidden_copies_are_not_shown() -> None:
    shown = e4.full_text([e4.render({"from": "a@x.com", "to": "b@x.com", "bcc": "c@x.com", "subject": "s"}, b"hello\n")])
    assert "a@x.com" in shown and "b@x.com" in shown and "hello" in shown and "c@x.com" not in shown


@pytest.mark.parametrize("seed", range(20))
def test_cutting_keeps_every_word_in_order(seed: int) -> None:
    rng = np.random.default_rng(seed)
    text = "\n".join(" ".join(f"w{rng.integers(99)}" for _ in range(rng.integers(0, 90))) for _ in range(12))
    found = e4.cut(text, 30)
    assert " ".join(found).split() == text.split()
    assert all(0 < words(p) <= 30 for p in found)


@pytest.mark.parametrize("seed", range(20))
def test_passages_never_exceed_the_budget(seed: int) -> None:
    rng = np.random.default_rng(seed)
    mails = [mail(i, " ".join(f"w{rng.integers(50)}" for _ in range(rng.integers(1, 300)))) for i in range(5)]
    for budget in (0, 5, 40, 150, 10_000):
        assert words(e4.pack("w1 w2 w3", mails, budget, words)) <= budget
    # With enough room, everything is there
    assert sorted(e4.pack("w1", mails, 10_000, words).split()) == sorted(
        w for m in mails for w in (m["title"] + " " + m["rest"]).split())


def test_passages_find_the_message_the_question_is_about() -> None:
    mails = [mail(i, "filler " * 50) for i in range(4)] + [mail(4, "The turbine contract costs ninety dollars.")]
    assert "turbine" in e4.pack("What does the turbine contract cost?", mails, 30, words)


def test_questions_with_a_refusal_or_equal_answers_are_dropped() -> None:
    row = {"gold_answers": ["Monday", "Monday", "It is not mentioned", "Bob"],
           "incorrect_answers": [["Tuesday", "Friday"], ["monday!", "Friday"], ["Ann", "Bob"], ["Ann", "The email does not say"]]}
    assert e4.usable_questions(row) == [0]


def test_sets_respect_audiences_and_length() -> None:
    owner = frozenset([0])
    # Readers alternate between {1, 2} and {1, 3}; every message has a question
    messages = [message(i, {0, 1, 2} if i % 2 else {0, 1, 3}) for i in range(30)]
    chars = dict.fromkeys(messages, 100)
    keys = {m.key for m in messages}
    sets, usable = e4.pick_sets(messages, owner, chars, keys, "recent", 12, np.random.default_rng(0))
    assert usable == 6 and len(sets) == 6
    for s in sets:
        target = s["mails"][s["asked"]]
        assert len(s["mails"]) == 5 and s["colleague_reads"][s["asked"]]
        assert target in s["same_audience"] and len(s["same_audience"]) <= 5
        assert {m.audience for m in s["same_audience"]} == {target.audience}
        # What the sample report counts: every such entry reaches beyond these five messages, the last one only backwards
        assert s["facts"]["from_outside"] and s["facts"]["later"] == (max(m.timestamp for m in s["same_audience"]) > s["mails"][-1].timestamp)
        assert s["joint_readers"] == 1  # reader 1 is on every message
        assert all(s["colleague_reads"]) or s["colleague_reads"] == [m.audience >= {0, 1, 2 if 2 in target.audience else 3} for m in s["mails"]]
    # A set that is too long is not used, and a set without a question is not either
    assert e4.pick_sets(messages, owner, dict.fromkeys(messages, 5_000), keys, "recent", 12, np.random.default_rng(0))[1] == 0
    assert e4.pick_sets(messages, owner, chars, {messages[7].key}, "recent", 12, np.random.default_rng(0))[1] == 1


def test_a_colleague_only_sees_their_own_messages() -> None:
    it = item([True, False, True, False, False])
    notes = e4.write_notes(StandIn(), [it])[0]
    shown = e4.evidence(it, notes, words)
    for arm in ("colleague/full", "colleague/passages", "colleague/fixed_passages"):
        assert "SECRET1" not in shown[arm] and "SECRET3" not in shown[arm]
    assert "SECRET0" in shown["colleague/full"] and "SECRET2" in shown["colleague/full"]
    texts = [n["text"] for n in notes["each"]]
    assert shown["colleague/per_message"] == texts[0] + "\n\n" + texts[2]
    assert words(shown["owner/passages"]) <= words(shown["owner/joint"])
    assert words(shown["colleague/passages"]) <= words(shown["owner/joint"])


def test_hidden_mail_can_change_the_matched_passages_but_never_the_fixed_ones() -> None:
    """The matched room is the length of the joint summary, and that also covers messages the colleague may not read."""
    it = item([True, False, True, False, False])
    notes = e4.write_notes(StandIn(), [it])[0]
    short, long = ({**notes, "joint": {"text": "w " * n}} for n in (16, 60))  # as if the hidden messages had less or more to say
    few, many = e4.evidence(it, short, words), e4.evidence(it, long, words)
    assert few["colleague/passages"] != many["colleague/passages"]
    for asker in ("owner", "colleague"):
        assert few[f"{asker}/fixed_passages"] == many[f"{asker}/fixed_passages"]
    assert words(many["owner/fixed_passages"]) <= e4.FIXED_ROOM
    other = {**it, "mails": [m if reads else mail(9, "SOMETHING ELSE " * 30) for m, reads in zip(it["mails"], it["colleague_reads"])]}
    assert e4.evidence(other, long, words)["colleague/fixed_passages"] == many["colleague/fixed_passages"]


def test_identical_prompts_are_asked_once() -> None:
    it, reader = item([True] * 5), StandIn()
    shown = e4.evidence(it, e4.write_notes(reader, [it])[0], words)
    row = e4.score_rows(reader, [it], [shown])[0]
    # A colleague who may read everything sees the same per-message notes and passages as the owner
    assert set(row["scores"]) == set(shown) and len(reader.asked) == len(set(shown.values())) < len(shown)
    assert shown["colleague/passages"] == shown["owner/passages"] and row["scores"]["colleague/passages"] == row["scores"]["owner/passages"]


def test_notes_are_written_once_and_never_see_the_question() -> None:
    reader = StandIn()
    it = item([True] * 5)
    it["same_audience"] = it["mails"][:1]  # the same request as the note on that single message
    notes = e4.write_notes(reader, [it, {**it, "id": "copy"}])
    assert len(reader.seen) == 1 + 5
    assert notes[0]["same_audience"] == notes[0]["each"][0] and notes[1]["joint"] == notes[0]["joint"]
    assert not any(it["question"] in p for p in reader.seen)


def test_rows_hold_no_text() -> None:
    it = item([True, False, True, False, False])
    reader = StandIn()
    rows = e4.score_rows(reader, [it], [e4.evidence(it, e4.write_notes(reader, [it])[0], words)])
    saved = json.dumps(rows)
    assert not any(secret in saved for secret in ("SECRET", "price", "topic", "note 0", "one", "two"))


@pytest.mark.parametrize("letter, expected", [("A", "right"), ("B", "wrong"), ("C", "wrong"), ("D", "declined")])
def test_outcomes(letter: str, expected: str) -> None:
    def scored(reads: list[bool]) -> dict[str, Any]:
        it = item(reads)
        reader = StandIn(letter)
        return e4.score_rows(reader, [it], [e4.evidence(it, e4.write_notes(reader, [it])[0], words)])[0]

    some, every = scored([True, False, True, False, False]), scored([True] * 5)
    assert e4.outcome(some, "owner/joint") == expected == e4.outcome(some, "colleague/passages")
    assert e4.outcome(some, "colleague/joint") == "no entry"  # one message is hidden from this colleague
    assert e4.outcome(every, "colleague/joint") == expected
    assert e4.outcome(some, "colleague/same_audience") == e4.outcome(some, "owner/same_audience")


def test_every_mailbox_counts_the_same() -> None:
    rows = [{"box": 1, "v": 1.0}] * 9 + [{"box": 2, "v": 0.0}]
    assert e4.box_means(rows, lambda r: r["v"]).tolist() == [100.0, 0.0]


def test_p_values_and_verdicts() -> None:
    assert e4.flip_p(np.zeros(50)) == 1.0
    assert e4.flip_p(np.full(50, 10.0)) < 0.001
    assert e4.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert e4.verdict(-9, -2, 0.01) == "costs accuracy"
    assert e4.verdict(2, 9, 0.01) == "raises accuracy"
    assert e4.verdict(-4, 3, 0.6) == e4.verdict(1, 9, 0.2) == "no loss above 5 points"
    assert e4.verdict(-6, 3, 0.6) == "unclear"


def test_the_forced_choice_leaves_out_d_and_uses_no_notes_without_an_entry() -> None:
    row = {"messages": 5, "readable": 5, "gold": 1, "scores": {"none": [9, 1, 2, 3], "owner/joint": [1, 5, 2, 8], "colleague/passages": [1, 5, 2, 8]}}
    assert e4.outcome(row, "colleague/joint") == "declined" and e4.right_if_forced(row, "colleague/joint")
    locked = {**row, "readable": 2}
    assert e4.outcome(locked, "colleague/joint") == "no entry" and not e4.right_if_forced(locked, "colleague/joint")
    assert e4.right_if_forced(locked, "colleague/passages") and not e4.right_if_forced(locked, "none")


def test_equal_scores_go_to_the_earlier_letter() -> None:
    row = {"messages": 1, "readable": 1, "gold": 0, "scores": {"none": [2.0, 1.0, 0.0, 2.0]}}
    assert e4.outcome(row, "none") == "right"


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("mixed", [False, True])
def test_batches_fit_with_padding_and_the_largest_limit(seed: int, mixed: bool) -> None:
    """Long prompts with a small limit come right before short prompts with a large one, which once broke the bound."""
    rng = np.random.default_rng(seed)
    reader = object.__new__(e4.Reader)
    reader.most, reader.room, reader.count = 8, 2_000, words
    caps = [int(c) for c in rng.choice([80, 160, 400], 60)]
    prompts = ["w " * int(rng.integers(300, 1_500) if cap == 80 else rng.integers(1, 200)) for cap in caps]
    groups = list(reader.batches(prompts, caps, mixed))
    assert sorted(i for g in groups for i in g) == list(range(60)) and (not mixed or [i for g in groups for i in g] == list(range(60)))
    for g in groups:
        assert len(g) <= 8
        assert len(g) == 1 or (max(words(prompts[i]) for i in g) + max(caps[i] for i in g)) * len(g) <= 2_000


def tiny_reader(tied: bool = False) -> e4.Reader:
    """A tiny random model on the CPU. Its prompts are token numbers separated by spaces."""
    torch = pytest.importorskip("torch")
    from transformers import GraniteConfig, GraniteForCausalLM

    torch.manual_seed(0)
    reader = object.__new__(e4.Reader)
    reader.torch, reader.device, reader.letters, reader.stops = torch, "cpu", [[7], [8], [9], [10]], {1}
    reader.model = GraniteForCausalLM(GraniteConfig(
        vocab_size=50, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        tie_word_embeddings=tied, pad_token_id=0, eos_token_id=1, logits_scaling=1.0)).eval()

    def encode(prompts: list[str]) -> dict[str, Any]:
        ids = [[int(x) for x in p.split()] for p in prompts]
        width = max(map(len, ids))
        return {"input_ids": torch.tensor([[0] * (width - len(x)) + x for x in ids]),
                "attention_mask": torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in ids])}

    reader.encode = encode
    reader.tok = type("Tok", (), {"pad_token_id": 0, "decode": lambda self, row, **_: " ".join(map(str, row))})()
    return reader


@pytest.mark.parametrize("tied", [True, False])
def test_letter_scores_match_the_model_and_do_not_depend_on_padding(tied: bool) -> None:
    """The scores we compute ourselves are the model's own, alone and in a padded batch."""
    reader = tiny_reader(tied)
    prompts = ["3 4 5 6 11 12 13", "21 22"]
    together = reader.score_batch(prompts)
    for prompt, (scores, share) in zip(prompts, together):
        with reader.torch.inference_mode():
            logits = reader.model(**reader.encode([prompt])).logits[0, -1]
        assert scores == pytest.approx(logits[[7, 8, 9, 10]].tolist(), abs=1e-4)
        assert share == pytest.approx(float(logits.softmax(-1)[[7, 8, 9, 10]].sum()), abs=1e-5)


def test_an_overflow_stops_the_run() -> None:
    """One weight that makes a value overflow somewhere inside: both ways of using the model must raise an error."""
    reader = tiny_reader()
    prompts = ["3 4 5 6 11 12 13", "21 22"]
    assert len(reader.score_batch(prompts)) == len(reader.write_batch(prompts, [4, 6])) == 2
    reader.model.model.layers[0].mlp.up_proj.weight.data[0, 0] = float("inf")
    with pytest.raises(FloatingPointError):
        reader.score_batch(prompts)
    with pytest.raises(FloatingPointError):
        reader.write_batch(prompts, [4, 6])


def test_the_largest_values_are_found_wherever_they_are() -> None:
    reader = tiny_reader()
    prompts = ["3 4 5 6 11 12 13", "21 22"]
    before = e4b.largest_values(reader, prompts)
    assert before["value"] > 0 and before["attention_score"] > 0
    attention = reader.model.model.layers[1].self_attn
    attention.q_proj.weight.data *= 100  # the raw scores of this layer grow by the same factor
    after = e4b.largest_values(reader, prompts)
    assert after["attention_score"] > 20 * before["attention_score"] and after["value"] > before["value"]
    attention.q_proj.weight.data /= 100
    reader.model.model.layers[0].mlp.gate_proj.weight.data *= 1e6
    assert e4b.largest_values(reader, prompts)["value"] > 1e4
    assert reader.torch.nn.functional.scaled_dot_product_attention.__module__ != e4b.__name__  # the watcher is gone again


@pytest.mark.parametrize("value, score, same, fast, fails", [
    (16_376, 51_500, 86, 85.0, None),
    (16_377, 1, 90, 50.0, "values_far_below_the_limit"),
    (1, 51_501, 90, 50.0, "values_far_below_the_limit"),
    (float("nan"), 1, 90, 50.0, "values_far_below_the_limit"),
    (1, 1, 85, 50.0, "same_letters"),
    (1, 1, 90, 85.1, "saves_time"),
])
def test_the_rule_for_the_number_format(value: float, score: float, same: int, fast: float, fails: str | None) -> None:
    rule = e4b.decide({"value": value, "attention_score": score}, same, 90, {"bfloat16": 100.0, "float16": fast})
    assert [name for name, held in rule.items() if not held] == ([fails] if fails else [])


def test_both_formats_are_compared_on_the_same_prompts(workplace: Path, tmp_path: Path) -> None:
    """The whole small job with the stand-in model, as the queue runs it: float16 answers use the notes written in bfloat16."""
    model, folder = "Qwen3.5-4B", tmp_path / "trial"
    for form in e4.FORMATS:
        work = folder / form
        work.mkdir(parents=True)
        (work / "items.jsonl").write_text((workplace / "items.jsonl").read_text())
        save_check(work, number_format=form)
        ask = dict(model=model, split="dev", kind="recent", work=work, device="cpu", sets=e4b.SETS)
        e4.run(stage="gates", **ask)
        e4.run(stage="notes", **ask)
        notes = e4.rows_path(work, model, "dev", "recent", "notes")
        if form == "float16":
            notes.rename(notes.with_name("own_" + notes.name))
            notes.write_text(e4.rows_path(folder / "bfloat16", model, "dev", "recent", "notes").read_text())
        else:
            (work / f"values_{model}.json").write_text(json.dumps({"prompts": 1, "longest_prompt": 9, "largest": {"value": 100.0, "attention_score": 100.0}}))
        e4.run(stage="answers", **ask)
    for form, pace in (("bfloat16", 10.0), ("float16", 6.0)):  # made-up times, so that the outcome is known
        for path in (folder / form).glob("*_dev_recent*.jsonl"):
            save(path, [{**r, "seconds": pace} for r in e4.read_jsonl(path)])
    found = e4b.compare(model, folder)
    assert (found["questions"], found["identical_prompts"], found["same_letter"]) == (5, 55, 55)
    assert found["seconds"] == {"bfloat16": dict.fromkeys(("gates", "notes", "answers"), 50.0), "float16": dict.fromkeys(("gates", "notes", "answers"), 30.0)}
    assert found["number_format"] == "float16" and "SECRET" not in json.dumps(found)
    disturbed = e4b.compare(model, folder, disturbed=True)  # same numbers, but the timing does not count
    assert disturbed["number_format"] == "bfloat16" and disturbed["seconds"] == found["seconds"]
    assert [point for point, held in disturbed["rule"].items() if not held] == ["timing_undisturbed"]

    answers = e4.rows_path(folder / "float16", model, "dev", "recent", "answers")
    rows = e4.read_jsonl(answers)
    save(answers, [{**r, "scores": {arm: [0.0, 1.0, 0.0, 0.0] for arm in r["scores"]}} for r in rows])  # other letters
    assert e4b.compare(model, folder)["number_format"] == "bfloat16"
    save(answers, [{**r, "tokens": {arm: n + 1 for arm, n in r["tokens"].items()}} for r in rows])  # other prompts
    with pytest.raises(SystemExit, match="did not see the same prompts"):
        e4b.compare(model, folder)
    answers.unlink()  # float16 stopped before the end
    assert e4b.compare(model, folder)["rule"] == {"finished_in_float16": False}
    assert e4b.compare(model, folder)["number_format"] == "bfloat16"


def test_analysis_recovers_known_rates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """40 mailboxes with 4 questions each. Passages are always right; the joint summary is right half the time."""
    monkeypatch.setattr(e4, "MAIN_SETS", 4)
    right, wrong, none = [1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]
    gates, answers = [], []
    for box in range(40):
        for k in range(4):
            base = {"id": f"{box:02d}-{k}", "box": box, "order": k, "messages": 5, "readable": 5 if k == 0 else 2, "split": "main", "kind": "recent",
                    "gold": 0, "asked": k, "group": 1 if k < 2 else 5}
            gates.append({**base, "scores": {"owner/full": right, "none": none}, "tokens": {"owner/full": 900, "none": 0},
                          "mass": {"owner/full": 0.8, "none": 0.6}})
            arms = {"owner/joint": right if k < 2 else wrong, "owner/passages": right, "owner/per_message": right,
                    "owner/same_audience": right, "colleague/full": right, "colleague/passages": right, "colleague/per_message": none,
                    "owner/fixed_passages": right, "colleague/fixed_passages": right if k < 2 else none}
            answers.append({**base, "scores": arms, "tokens": {**dict.fromkeys(arms, 100), "colleague/passages": 100 * (box > 0)}, "mass": dict.fromkeys(arms, 1.0),
                            "same_passages": {"owner": True, "colleague": k < 2},
                            "notes": {"joint": [[300, k == 3]], "each": [[80, n == k and k > 1] for n in range(5)], "same_audience": [[80, k == 0]]}})
    files = {stage: e4.rows_path(tmp_path, "M", "main", "recent", stage) for stage in ("gates", "answers")}
    save_sample(tmp_path, gates)
    save(files["gates"], gates)
    save(files["answers"], answers)
    (tmp_path / "setup_M_main_recent.json").write_text('{"script_sha256": "abc"}')
    found = e4.analyze("M", tmp_path)
    assert (found["mailboxes"], found["questions"], found["sets_per_mailbox"], found["setup"]) == (40, 160, 4, {"script_sha256": "abc"})
    assert found["shares"]["owner/joint"]["right"]["mean"] == 50 and found["shares"]["none"]["declined"]["mean"] == 100
    assert found["shares"]["colleague/joint"]["no entry"]["mean"] == 75
    assert found["T1_colleague_passages_minus_joint"]["mean"] == 75  # right on 1 of 4 joint entries they may read
    assert found["tests"]["T2"]["mean"] == 50 and found["tests"]["T2"]["verdict"] == "raises accuracy"
    # Three of the four rounds are closed to the colleague. Both parts of the estimate add up to it
    parts = found["T1_in_two_parts"]
    assert (parts["joint_entry_closed"]["mean"], parts["joint_entry_open"]["mean"]) == (75, 0)
    without = found["colleagues_without_a_joint_entry"]
    assert (without["questions"], without["mailboxes"], without["passages_minus_no_notes"]["mean"]) == (120, 40, 100)
    assert without["passages_minus_no_notes_if_forced_to_choose"]["mean"] == 0  # without D, the first of three equal scores is right here
    fixed = found["passages_with_a_fixed_room"]
    assert fixed["tokens"] == 200 and fixed["owner"]["minus_matched_room"]["mean"] == 0 and fixed["owner"]["minus_joint_summary"]["mean"] == 50
    assert (fixed["colleague"]["other_passages_than_with_the_matched_room"]["mean"], fixed["colleague"]["minus_matched_room"]["mean"]) == (50, -50)
    assert fixed["colleague"]["minus_joint_summary"]["mean"] == 25 and found["shares"]["colleague/fixed_passages"]["declined"]["mean"] == 50
    limit = {k: (v["mean"], v["all_notes"]) for k, v in found["notes_that_hit_the_limit"].items()}
    assert limit == {"joint": (25, 25), "each": (10, 10), "same_audience": (25, 25)}
    # The joint summary hits its limit in round 4, the asked message's own summary in rounds 3 and 4, the same-audience summary in round 1
    split = {t: {k: (v["questions"], v["mailboxes"], round(v["difference"]["mean"], 2)) for k, v in found["tests_by_whether_a_compared_summary_hit_its_limit"][t].items()}
             for t in ("T2", "T3", "T4")}
    assert split == {"T2": {"no": (120, 40, 33.33), "yes": (40, 40, 100)}, "T3": {"no": (80, 40, 0), "yes": (80, 40, 100)},
                     "T4": {"no": (80, 40, 50), "yes": (80, 40, 50)}}
    assert found["tokens"]["owner/joint"]["mean"] == 100 and found["tokens"]["colleague/passages"]["mean"] == 97.5
    assert {arm: v["questions"] for arm, v in found["questions_where_no_passage_fits"].items()} == {
        "owner/passages": 0, "colleague/passages": 4, "owner/fixed_passages": 0, "colleague/fixed_passages": 0}
    assert found["questions_where_no_passage_fits"]["colleague/passages"]["right"] == 4
    assert set(found["questions_with_equal_best_scores"].values()) == {0}
    by_size = found["T4_by_messages_behind_the_entry"]
    assert (by_size["one"]["mean"], by_size["five"]["mean"], by_size["five"]["questions"]) == (0, 100, 80)
    assert [v["joint"]["mean"] for v in found["owner_right_by_position_of_the_message"].values()] == [100, 100, 0, 0]
    assert found["colleague_right_by_messages_readable"][5]["joint"]["mean"] == 100 and found["colleague_right_by_messages_readable"][2]["joint"]["mean"] == 0
    assert found["mean_probability_on_the_letters"]["none"] == 0.6
    # Two of four rounds are allowed only when the clock has run out, and one round never
    with pytest.raises(SystemExit, match="The plan allows"):
        e4.analyze("M", tmp_path, sets=2)
    monkeypatch.setattr(e4, "CLOCK", 0)
    early = e4.analyze("M", tmp_path, sets=2)
    assert (early["questions"], early["sets_per_mailbox"], early["shares"]["owner/joint"]["right"]["mean"]) == (80, 2, 100)
    with pytest.raises(SystemExit, match="The plan allows"):
        e4.analyze("M", tmp_path, sets=1)
    # A missing mailbox, a double row and a row from another sample are all refused, in both stages
    for stage, rows in (("gates", gates), ("answers", answers)):
        for bad, message_ in ((rows[4:], "finish the run first"), ([*rows, rows[0]], "finish the run first"),
                              ([{**rows[0], "gold": 1}, *rows[1:]], "does not belong")):
            save(files[stage], bad)
            with pytest.raises(SystemExit, match=message_):
                e4.analyze("M", tmp_path)
        save(files[stage], rows)
    # A model that guesses too well without notes gives no result
    save(files["gates"], [{**r, "scores": {**r["scores"], "none": right}} for r in gates])
    with pytest.raises(SystemExit, match="did not pass"):
        e4.analyze("M", tmp_path)


def test_groups_average_within_each_mailbox_first(tmp_path: Path) -> None:
    """One mailbox has three questions about the first message, the other one. Pooling would give 75, mailboxes give 50."""
    rows = [{"id": f"{box}-{k}", "box": box, "order": k, "messages": 2, "readable": 1, "split": "dev", "kind": "thread", "gold": 0, "asked": 0, "group": 0,
             "tokens": {}, "mass": {}} for box, n in ((1, 3), (2, 1)) for k in range(n)]
    arms = [f"{asker}/{store}" for asker in ("owner", "colleague") for store in ("per_message", "passages", "fixed_passages")] + ["owner/joint", "colleague/full"]
    scores = lambda r, names: {a: [1.0, 0, 0, 0] if r["box"] == 1 else [0, 1.0, 0, 0] for a in names}
    save_sample(tmp_path, rows)
    for stage, names in (("gates", ("owner/full", "none")), ("answers", arms)):
        save(e4.rows_path(tmp_path, "M", "dev", "thread", stage),
             [{**r, "scores": scores(r, names), "tokens": dict.fromkeys(names, 1), "mass": dict.fromkeys(names, 1.0), "notes": {"joint": [[1, False]], "each": [[1, False]] * 2},
               "same_passages": {"owner": True, "colleague": True}} for r in rows])
    (tmp_path / "setup_M_dev_thread.json").write_text("{}")
    found = e4.analyze("M", tmp_path, "dev", "thread")["owner_right_by_position_of_the_message"][0]
    assert (found["questions"], found["mailboxes"], found["joint"]["mean"]) == (4, 2, 50) and found["joint"]["ci95"] == [0, 100]


@pytest.mark.parametrize("lucky, readable, usable", [(1, 4, True), (2, 4, False), (0, 2, False)])
def test_controls_decide_whether_a_model_counts(lucky: int, readable: int, usable: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Of 5 sets per mailbox, the model guesses `lucky` without notes and gets `readable` right with the full text."""
    monkeypatch.setattr(e4, "MAIN_SETS", 5)
    right, declined = [1.0, 0, 0, 0], [0, 0, 0, 1.0]
    rows = [{"id": f"{box}-{k}", "box": box, "order": k, "gold": 0, "split": "main", "kind": "recent", "asked": 0, "messages": 1, "readable": 1, "group": 1,
             "mass": {"none": 1.0, "owner/full": 1.0}, "scores": {"none": right if k < lucky else declined, "owner/full": right if k < readable else declined}}
            for box in range(10) for k in range(5)]
    save_sample(tmp_path, rows)
    path = e4.rows_path(tmp_path, "M", "main", "recent", "gates")
    save(path, rows)
    found = e4.controls("M", tmp_path)
    assert (found["shares"]["none"]["right"]["mean"], found["shares"]["owner/full"]["right"]["mean"]) == (20 * lucky, 20 * readable)
    assert found["usable_as_evidence"] is usable and found["questions"] == 50
    save(path, [r for r in rows if r["box"] != 3])  # a whole mailbox is missing
    with pytest.raises(SystemExit, match="finish the run first"):
        e4.controls("M", tmp_path)


def save_check(work: Path, **changes: Any) -> Path:
    """What the check leaves behind for the later runs."""
    path = e4.check_path(work, "Qwen3.5-4B")
    path.write_text(json.dumps({"prompts_per_batch": 8, "tokens_per_batch": 24_000, "number_format": "bfloat16"} | changes))
    return path


@pytest.fixture
def workplace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty results folder, a stand-in for the model, and five mailboxes in a development and a main sample of both kinds."""
    results, work = tmp_path / "results", tmp_path / "work"
    results.mkdir()
    work.mkdir()
    monkeypatch.setattr(e4, "RESULTS", results)
    monkeypatch.setattr(e4, "MAIN_SETS", 1)
    monkeypatch.setattr(e4, "THREAD_SETS", 1)
    monkeypatch.setattr(e4, "Reader", lambda model, device, most, room, form: StandIn("A"))
    save(work / "items.jsonl", [{**item([True, n % 2 == 0, True], kind), "id": f"{split}-{kind}-{n}", "box": n, "split": split}
                                for split in ("dev", "main") for kind in ("recent", "thread") for n in range(5)])
    save_check(work)
    return work


@pytest.mark.parametrize("kind", ["recent", "thread"])
def test_the_three_stages_run_in_order_and_resume(kind: str, workplace: Path) -> None:
    ask = dict(model="Qwen3.5-4B", split="dev", kind=kind, work=workplace, device="cpu", chunk=2)
    with pytest.raises(SystemExit, match="some notes are missing"):
        e4.run(stage="answers", **ask)
    for stage in ("gates", "notes", "answers"):
        e4.run(stage=stage, limit=3, **ask)  # stopped early
        e4.run(stage=stage, **ask)  # picks up the other two
        e4.run(stage=stage, **ask)  # nothing left to do
    answers = e4.read_jsonl(e4.rows_path(workplace, "Qwen3.5-4B", "dev", kind, "answers"))
    assert sorted(r["id"] for r in answers) == [f"dev-{kind}-{n}" for n in range(5)]
    expected = {"joint": [[22, False]], "each": [[22, True]] * 3}
    if kind == "recent":
        expected["same_audience"] = [[22, False]]
    assert all(r["notes"] == expected for r in answers)
    assert not list(e4.RESULTS.iterdir())  # rows stay outside the repository
    assert not any("SECRET" in path.read_text() for path in workplace.glob("rows_*"))
    found = e4.analyze("Qwen3.5-4B", workplace, "dev", kind)
    assert found["questions"] == 5 and set(found["tests"]) == ({"T2", "T3", "T4"} if kind == "recent" else {"T2", "T3"})
    assert found["shares"]["colleague/joint"]["no entry"]["mean"] == 40.0
    assert found["setup"]["prompts_per_batch"] == 8 and len(found["setup"]["script_sha256"]) == 64
    assert found["setup"]["number_format"] == "bfloat16"


def test_rows_from_another_setup_are_never_continued(workplace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ask = dict(model="Qwen3.5-4B", split="dev", kind="recent", work=workplace, device="cpu", stage="gates")
    e4.run(limit=2, **ask)
    for other in ({"prompts_per_batch": 1}, {"number_format": "float16"}):
        save_check(workplace, **other)
        with pytest.raises(SystemExit, match="another setup"):
            e4.run(**ask)
    path = save_check(workplace)
    e4.run(limit=3, **ask)
    monkeypatch.setattr(e4, "__file__", str(Path(__file__)))  # another version of the script
    with pytest.raises(SystemExit, match="another setup"):
        e4.run(**ask)
    path.unlink()
    with pytest.raises(SystemExit, match="run the check first"):
        e4.run(**ask)


def test_main_notes_need_passed_controls_and_time_on_the_clock(workplace: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ask = dict(model="Qwen3.5-4B", split="main", kind="recent", work=workplace, device="cpu")
    with pytest.raises(SystemExit, match="finish the run first"):  # no controls yet
        e4.run(stage="notes", **ask)
    e4.run(stage="gates", **ask)  # the stand-in always says A, so it is also right without notes
    with pytest.raises(SystemExit, match="did not pass the two controls"):
        e4.run(stage="notes", **ask)
    monkeypatch.setattr(e4, "MOST_WITHOUT_NOTES", 100.0)
    monkeypatch.setattr(e4, "CLOCK", 0)
    with pytest.raises(SystemExit, match="clock"):
        e4.run(stage="notes", **ask)
    monkeypatch.undo()


class SmallReader(StandIn):
    """Stands in for the model in the check. In a batch, the first `moved` questions get another letter."""

    moved = 0
    tok = None

    def __init__(self, model: str, device: str, most: int, room: int, form: str) -> None:
        super().__init__("A")

    def write_batch(self, prompts: list[str], caps: list[int]) -> list[dict[str, Any]]:
        return super().write(prompts, caps)

    def write(self, prompts: list[str], caps: list[int], mixed: bool = False) -> list[dict[str, Any]]:
        return super().write(prompts, caps)

    def score_batch(self, prompts: list[str]) -> list[tuple[list[float], float]]:
        return [([1.0, 0.0, 0.0, 0.0], 0.9) for _ in prompts]

    def choose(self, prompts: list[str], mixed: bool = False) -> list[tuple[list[float], float]]:
        assert mixed and len(prompts) == 24 == len(set(prompts))
        return [([0.0, float(n < self.moved), 0.0, 0.0] if n < self.moved else [1.0, 0.0, 0.0, 0.0], 0.9) for n in range(24)]


@pytest.mark.parametrize("moved, most", [(0, 8), (1, 8), (2, 1)])
def test_the_check_turns_batching_off_when_two_letters_change(moved: int, most: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(e4, "Reader", type("Moved", (SmallReader,), {"moved": moved, "tok": type("Tok", (), {"encode": lambda self, text, **_: []})()}))
    save(tmp_path / "items.jsonl", [{**item([True] * 5), "id": str(n), "box": n, "split": "dev", "question": f"question {n}"} for n in range(30)])
    e4.check("M", tmp_path, "cpu", 8, 24_000, "float16")
    found = json.loads(e4.check_path(tmp_path, "M").read_text())
    assert (found["letters_changed_by_the_batch"], found["prompts_per_batch"], found["questions"]) == (moved, most, 24)
    assert found["number_format"] == "float16"
