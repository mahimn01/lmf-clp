"""Should the models of the real-mail experiment calculate in float16 or in bfloat16?

WHAT IT DOES
    Both formats take 16 bits per number. The models are published in bfloat16. float16 is more exact, and the GPU of our
    Mac works faster with it, but numbers above 65,504 overflow. Before the development run, every model does the same
    small job in both formats: all stages of exp4_email_qa.py on the first two development sets of each mailbox. This
    script measures how large the numbers inside the model get and then applies the rule of Section 11 of the plan.
HOW TO RUN (from the repository root; FOLDER holds one work folder per format, named bfloat16 and float16)
    1. For each format: exp4_email_qa.py check --form FORMAT, then run --split dev --sets 2 for gates, notes, answers.
       The float16 answers use the notes written in bfloat16, so both formats see the same prompts. The notes that
       float16 wrote itself are renamed to own_notes_... and only count for the time.
    2. values    GPU, minutes. Needs the finished bfloat16 job.
           python experiments/exp4b_number_format.py values --model Qwen3.5-4B --folder FOLDER
    3. compare   CPU, seconds. Prints and saves the decision. With --disturbed the model stays with bfloat16, because
       other programs disturbed the timing twice.
           python experiments/exp4b_number_format.py compare --model Qwen3.5-4B --folder FOLDER [--disturbed]
WHAT IT CHANGES
    values writes one file to FOLDER/bfloat16. compare writes experiments/results/exp4b_number_format_<model>.json, which
    holds counts, times and largest values. Neither prints or saves text, or how many answers were right.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import exp4_email_qa as e4  # noqa: E402

SETS = 2  # development sets of each mailbox in the small job
LARGEST_NUMBER = 65_504  # of float16
LARGEST_SCORE = 206_000  # raw attention scores up to here gave correct float16 attention in our test (PyTorch 2.16, Mac GPU)
ROOM_ABOVE = 4  # the largest value we see must stay this many times below those limits
SAME_LETTERS, TIME_SAVED = 0.95, 0.15


def prompts_of_the_job(reader: Any, model: str, work: Path) -> list[str]:
    """Every prompt of the small job, then the five longest note prompts of the whole development sample."""
    dev = [it for it in e4.read_jsonl(work / "items.jsonl") if it["split"] == "dev"]
    notes = {row["id"]: row for row in e4.read_jsonl(e4.rows_path(work, model, "dev", "recent", "notes"))}
    out = []
    for it in dev:
        if it["kind"] == "recent" and it["order"] < SETS:
            shown = [e4.full_text(it["mails"]), "", *e4.evidence(it, notes[it["id"]], reader.count).values()]
            out += [reader.chat(e4.answer_prompt(text, it["question"], it["options"])) for text in shown]
            out += [reader.chat(e4.note_prompt(mails)) for mails in (it["mails"], it["same_audience"], *([m] for m in it["mails"]))]
    longest = sorted((reader.chat(e4.note_prompt(it["mails"])) for it in dev), key=reader.count)[-5:]
    return list(dict.fromkeys(out + longest))


def largest_values(reader: Any, prompts: Sequence[str]) -> dict[str, float]:
    """The largest number that goes into or comes out of any part of the model, and the largest raw attention score."""
    torch = reader.torch
    top = {name: torch.zeros((), device=reader.device) for name in ("value", "attention_score")}

    def note(name: str, found: Any) -> None:
        if isinstance(found, (list, tuple)):
            for part in found:
                note(name, part)
        elif torch.is_tensor(found) and found.is_floating_point() and found.numel():
            top[name] = torch.maximum(top[name], found.abs().amax().float())

    def around(_: Any, args: Any, named: dict[str, Any], out: Any) -> None:
        # Masks hold the lowest number of the format on purpose
        note("value", [args, [x for key, x in named.items() if "mask" not in key], out])

    attend = torch.nn.functional.scaled_dot_product_attention

    def watched(query: Any, key: Any, *rest: Any, **named: Any) -> Any:
        share = query.shape[1] // key.shape[1]  # query heads that use the same key head
        for head in range(query.shape[1]):  # one head at a time, because a full table of scores takes gigabytes
            note("attention_score", query[:, head].float() @ key[:, head // share].float().transpose(-1, -2))
        return attend(query, key, *rest, **named)

    hooks = [part.register_forward_hook(around, with_kwargs=True) for part in reader.model.modules()]
    torch.nn.functional.scaled_dot_product_attention = watched
    try:
        with torch.inference_mode():
            for prompt in prompts:
                reader.model(**reader.encode([prompt]), use_cache=False, logits_to_keep=1)
    finally:
        torch.nn.functional.scaled_dot_product_attention = attend
        for hook in hooks:
            hook.remove()
    return {name: float(x) for name, x in top.items()}


def values(model: str, folder: Path, device: str) -> None:
    work = folder / "bfloat16"
    reader = e4.Reader(model, device, form="bfloat16")
    prompts = prompts_of_the_job(reader, model, work)
    found = {"prompts": len(prompts), "longest_prompt": max(map(reader.count, prompts)), "largest": largest_values(reader, prompts)}
    (work / f"values_{model}.json").write_text(json.dumps(found, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(found, indent=1), flush=True)


def decide(largest: dict[str, float], same: int, prompts: int, seconds: dict[str, float]) -> dict[str, bool]:
    """The rule. All parts must hold for float16. A value that is not a number fails."""
    return {
        "values_far_below_the_limit": largest["value"] * ROOM_ABOVE <= LARGEST_NUMBER
        and largest["attention_score"] * ROOM_ABOVE <= LARGEST_SCORE,
        "same_letters": same >= SAME_LETTERS * prompts,
        "saves_time": seconds["float16"] <= (1 - TIME_SAVED) * seconds["bfloat16"],
    }


def compare(model: str, folder: Path, disturbed: bool = False) -> dict[str, Any]:
    """Both jobs side by side. A float16 job that did not finish, for example because a value overflowed, decides for bfloat16."""
    measured = json.loads((folder / "bfloat16" / f"values_{model}.json").read_text(encoding="utf-8"))
    path = lambda form, stage: e4.rows_path(folder / form, model, "dev", "recent", stage)
    scored = {(form, stage): e4.complete(folder / form, model, "dev", "recent", stage, SETS)
              for form in e4.FORMATS for stage in ("gates", "answers") if form == "bfloat16" or path(form, stage).exists()}
    out: dict[str, Any] = {"model": model, "questions": len(scored["bfloat16", "gates"]), **measured}
    if ("float16", "answers") not in scored:
        return out | {"rule": {"finished_in_float16": False}, "number_format": "bfloat16"}

    same = prompts = 0
    for stage in ("gates", "answers"):
        for b, f in zip(scored["bfloat16", stage], scored["float16", stage]):
            if b["id"] != f["id"] or b["tokens"] != f["tokens"]:
                raise SystemExit(f"{model} {stage}: the two formats did not see the same prompts")
            prompts += len(b["scores"])
            same += sum(x.index(max(x)) == f["scores"][arm].index(max(f["scores"][arm])) for arm, x in b["scores"].items())
    notes = {"bfloat16": e4.read_jsonl(path("bfloat16", "notes"))}
    own = path("float16", "notes")
    notes["float16"] = e4.read_jsonl(own.with_name("own_" + own.name))
    stages = {form: {"gates": scored[form, "gates"], "notes": notes[form], "answers": scored[form, "answers"]} for form in e4.FORMATS}
    seconds = {form: {stage: round(sum(r["seconds"] for r in rows), 1) for stage, rows in parts.items()} for form, parts in stages.items()}
    rule = {"finished_in_float16": True, "timing_undisturbed": not disturbed, **decide(measured["largest"], same, prompts, {form: sum(s.values()) for form, s in seconds.items()})}
    return out | {"identical_prompts": prompts, "same_letter": same, "seconds": seconds, "rule": rule,
                  "number_format": "float16" if all(rule.values()) else "bfloat16"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("values", "compare"))
    ap.add_argument("--model", choices=e4.MODELS, required=True)
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--disturbed", action="store_true")
    args = ap.parse_args()
    if args.command == "values":
        values(args.model, args.folder, args.device)
        return
    result = compare(args.model, args.folder, args.disturbed)
    (e4.RESULTS / f"exp4b_number_format_{args.model}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
