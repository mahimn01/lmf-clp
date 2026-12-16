"""Modal H100 (unquantized bfloat16, batched vLLM) diagnostic controls for LMF-CLP MultiHop-RAG.

Runs three targeted controls on MultiHop-RAG (N=160) across Qwen/Qwen3.5-4B and Qwen/Qwen3.5-9B:
  1. Untruncated, prompt-matched, format-matched, zero-input-clipping LMF-Summary-Untrunc (max_tokens=1200)
     vs. Mono-Lattice-Untrunc (max_tokens=3000), saving every generated text and finish_reason.
  2. Full 2x2 cross-model writer x reader swap (4B-written artifacts read by 9B, and 9B-written read by 4B)
     for both Mono-Lattice-Untrunc and LMF-Summary-Untrunc to isolate writing vs. reading effects.
  3. Genuinely compact, untruncated Mono-Lattice-Short (~350-450 words total, max_tokens=1500) testing
     whether a tuple dossier smaller than retrieval's 4,780-char context saves tokens without losing accuracy.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import modal

APP_NAME = "lmf-clp-v4-controls-h100"
VOL_NAME = "lmf-kv-v2-vol"
LOCAL_ROOT = Path(__file__).resolve().parents[1]

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "vllm",
        "numpy>=2.0.0",
        "scipy>=1.14.0",
        "huggingface_hub>=0.30.0",
    )
    .add_local_dir(str(LOCAL_ROOT / "src" / "lmf_clp"), remote_path="/root/lmf_clp")
    .add_local_file(
        str(LOCAL_ROOT / "experiments" / "exp2_v2_overhaul_mlx.py"),
        remote_path="/root/exp2_v2_overhaul_mlx.py",
    )
    .add_local_dir(
        str(LOCAL_ROOT / "experiments" / "data" / "multihop_rag"),
        remote_path="/root/experiments/data/multihop_rag",
    )
)


def _format_prompt(tokenizer: Any, system_prompt: str, user_prompt: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
    return f"{system_prompt}\n\n{user_prompt}\n"


def _gen_batch(llm: Any, tokenizer: Any, pairs: list[tuple[str, str]], max_tokens: int) -> list[dict[str, Any]]:
    from vllm import SamplingParams

    if not pairs:
        return []
    prompts = [_format_prompt(tokenizer, s, u) for s, u in pairs]
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, params, use_tqdm=False)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    per_ms = wall_ms / max(1, len(pairs))
    res = []
    for req in outs:
        o0 = req.outputs[0]
        p_tok = len(req.prompt_token_ids)
        c_tok = len(o0.token_ids)
        res.append(
            {
                "text": o0.text,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "finish_reason": str(o0.finish_reason),
                "hit_cap": (str(o0.finish_reason) == "length") or (c_tok >= max_tokens),
                "wall_ms": round(per_ms, 2),
            }
        )
    return res


def _load_llm(model_id: str) -> tuple[Any, Any, str]:
    from vllm import LLM

    kwargs: dict[str, Any] = {
        "model": model_id,
        "dtype": "bfloat16",
        "max_model_len": 24576,
        "gpu_memory_utilization": 0.88,
        "enable_prefix_caching": False,
    }
    try:
        llm = LLM(**kwargs, limit_mm_per_prompt={"image": 0, "video": 0})
    except TypeError:
        llm = LLM(**kwargs)
    tok = llm.get_tokenizer()
    safe = "models--" + model_id.replace("/", "--")
    ref = Path(os.environ.get("HF_HOME", "/vol/hf_cache")) / "hub" / safe / "refs" / "main"
    sha = ref.read_text(encoding="utf-8").strip() if ref.exists() else "unpinned"
    return llm, tok, sha


def _summarize_arm(rows: list[dict[str, Any]], ingest_tokens: int, query_tokens: int, ctx_chars: float, ingest_cap_hits: int, ingest_calls: int) -> dict[str, Any]:
    import numpy as np

    rng = np.random.default_rng(42)
    ans = [r for r in rows if r["answerable"]]
    unans = [r for r in rows if not r["answerable"]]
    arr = np.array([1.0 if r["correct_allowed"] else 0.0 for r in ans], dtype=float)
    acc = float(arr.mean() * 100.0)
    boots = np.mean(rng.choice(arr, size=(2000, len(arr)), replace=True), axis=1) * 100.0
    ci = [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)]

    c_cnt = sum(1 for r in ans if r["correct_allowed"])
    a_cnt = sum(1 for r in ans if r["abstained_allowed"])
    w_cnt = sum(1 for r in ans if (not r["correct_allowed"]) and (not r["abstained_allowed"]))
    non_abst = [r for r in ans if not r["abstained_allowed"]]
    prec = (sum(1 for r in non_abst if r["correct_allowed"]) / len(non_abst) * 100.0) if non_abst else 0.0
    null_abst_cnt = sum(1 for r in unans if r["abstained_allowed"])
    null_abst = (null_abst_cnt / len(unans) * 100.0) if unans else 0.0
    joint_160 = (c_cnt + null_abst_cnt) / len(rows) * 100.0

    by_cat: dict[str, float] = {}
    for cat in ("inference_query", "comparison_query", "temporal_query"):
        sub = [r for r in ans if r["category"] == cat]
        if sub:
            by_cat[cat] = round(100.0 * sum(1 for r in sub if r["correct_allowed"]) / len(sub), 2)

    return {
        "n_answerable": len(ans),
        "n_null": len(unans),
        "answerable_acc_pct": round(acc, 2),
        "answerable_ci95": ci,
        "correct_ans": c_cnt,
        "abstained_ans": a_cnt,
        "wrong_ans": w_cnt,
        "answered_precision_pct": round(prec, 2),
        "null_abstention_pct": round(null_abst, 2),
        "joint_160_acc_pct": round(joint_160, 2),
        "by_category_acc_pct": by_cat,
        "avg_context_chars": round(ctx_chars, 1),
        "ingest_tokens": int(ingest_tokens),
        "query_tokens": int(query_tokens),
        "total_tokens": int(ingest_tokens + query_tokens),
        "ingest_calls": int(ingest_calls),
        "ingest_cap_hits": int(ingest_cap_hits),
        "qa_cap_hits": sum(1 for r in rows if r["hit_cap_allowed"]),
    }


def _mcnemar_exact(a: list[bool], b: list[bool]) -> float:
    from scipy import stats as sp_stats

    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    if n10 + n01 == 0:
        return 1.0
    return float(sp_stats.binomtest(min(n10, n01), n10 + n01, 0.5, alternative="two-sided").pvalue)


def _holm(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running = max(running, adj)
        out[k] = round(running, 8)
    return out


@app.function(gpu="H100", image=image, volumes={"/vol": vol}, timeout=1200)
def run_v4_controls_remote() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    import gc
    import sys
    import torch
    import vllm

    sys.path.insert(0, "/root")
    os.environ["HF_HOME"] = "/vol/hf_cache"
    import exp2_v2_overhaul_mlx as e2

    t0 = time.perf_counter()
    _, dv1_m, qs_m, mh_meta = e2.build_multihop_rag_v2_suite(Path("/root"), seed=2026)

    # Collect unique documents (79) and unique sorted tuples (116)
    unique_docs = sorted(dv1_m.keys())
    unique_tuples: list[tuple[str, ...]] = []
    seen_t: set[tuple[str, ...]] = set()
    for it in qs_m:
        tkey = tuple(sorted(set(it.doc_ids)))
        if tkey not in seen_t:
            seen_t.add(tkey)
            unique_tuples.append(tkey)

    # Aligned bullet-point prompt instructions with full selected article text (zero input clipping)
    def _prompt_sum_untrunc(doc_id: str, txt: str) -> tuple[str, str]:
        sys_p = (
            "Write a factual bullet-point memory note (~200-240 words) for the provided news article. "
            "Preserve the article title, source, publication date, named entities, dates, numbers, and specific factual claims. "
            "End cleanly once all key facts are covered."
        )
        return sys_p, f"### {doc_id} (v1)\n{txt}"

    def _prompt_mono_untrunc(tkey: tuple[str, ...]) -> tuple[str, str]:
        k = len(tkey)
        sys_p = (
            f"Write a factual bullet-point memory note (~200-240 words per article) covering all {k} provided news articles evenly. "
            "For each article, preserve the article title, source, publication date, named entities, dates, numbers, and specific factual claims. "
            "End cleanly once all key facts are covered."
        )
        body = "\n\n".join(f"### {d} (v1)\n{dv1_m[d]}" for d in tkey)
        return sys_p, body

    def _prompt_mono_short(tkey: tuple[str, ...]) -> tuple[str, str]:
        k = len(tkey)
        sys_p = (
            f"Write a compact factual bullet-point memory note (~350-450 words total across all {k} articles, "
            "strictly under 3,000 characters) covering all provided news articles evenly. "
            "Preserve key entities, sources, publication dates, numbers, and comparative claims. End cleanly once complete."
        )
        body = "\n\n".join(f"### {d} (v1)\n{dv1_m[d]}" for d in tkey)
        return sys_p, body

    sum_pairs = [_prompt_sum_untrunc(d, dv1_m[d]) for d in unique_docs]
    mono_untrunc_pairs = [_prompt_mono_untrunc(tk) for tk in unique_tuples]
    mono_short_pairs = [_prompt_mono_short(tk) for tk in unique_tuples]

    # Store all generated texts & token metadata per writer model
    artifacts: dict[str, dict[str, Any]] = {}
    shas: dict[str, str] = {}
    rows_out: dict[str, dict[str, list[dict[str, Any]]]] = {}
    arms_summary: dict[str, dict[str, Any]] = {}

    def _run_qa(llm: Any, tok: Any, reader_lbl: str, arm_lbl: str, ctxs: list[str], ing_toks: int, ing_caps: int, ing_calls: int) -> None:
        qa_pairs = [(e2.PLAIN_SYS_MH_ALLOWED, f"{c}\n\nQuestion: {it.question}") for c, it in zip(ctxs, qs_m)]
        outs = _gen_batch(llm, tok, qa_pairs, max_tokens=128)
        q_tok = 0
        rows = []
        for it, o in zip(qs_m, outs):
            q_tok += o["prompt_tokens"] + o["completion_tokens"]
            g = e2.grade_answer(o["text"].strip(), it, raw_full=o["text"])
            rows.append(
                {
                    "qid": it.qid, "category": it.category, "answerable": it.answerable, "gold": it.gold_answer,
                    "arm": arm_lbl, "pred_allowed": o["text"].strip(), "raw_allowed": o["text"],
                    "comp_toks_allowed": o["completion_tokens"], "hit_cap_allowed": o["hit_cap"],
                    "correct_allowed": g["correct"], "abstained_allowed": g["abstained"],
                    "unlabelled_err_allowed": (not g["abstained"]) and (not g["correct"]),
                }
            )
        rows_out.setdefault(reader_lbl, {})[arm_lbl] = rows
        avg_c = sum(len(c) for c in ctxs) / max(1, len(ctxs))
        summ = _summarize_arm(rows, ing_toks, q_tok, avg_c, ing_caps, ing_calls)
        arms_summary.setdefault(reader_lbl, {})[arm_lbl] = summ
        print(
            f"  [v4 {reader_lbl:15s}] {arm_lbl:28s}: acc={summ['answerable_acc_pct']:5.1f}% "
            f"({summ['correct_ans']}C/{summ['abstained_ans']}A/{summ['wrong_ans']}W) "
            f"joint={summ['joint_160_acc_pct']:5.1f}% ctx={summ['avg_context_chars']:6.0f}c "
            f"ingCap={ing_caps}/{ing_calls} totTok={summ['total_tokens']/1000:6.1f}k",
            flush=True,
        )

    def _build_sum_ctxs(sum_map: dict[str, str]) -> list[str]:
        ctxs = []
        for it in qs_m:
            tkey = sorted(set(it.doc_ids))
            ctxs.append("\n\n".join(f"### {d} (v1)\n{sum_map[d].strip()}" for d in tkey))
        return ctxs

    def _build_mono_ctxs(mono_map: dict[str, str]) -> list[str]:
        ctxs = []
        for it in qs_m:
            tk_str = "|".join(sorted(set(it.doc_ids)))
            ctxs.append(mono_map[tk_str].strip())
        return ctxs

    # Reuse already-generated untruncated artifacts from volume if present (zero redundant ingestion!)
    texts_ckpt = Path("/vol/results/exp2_v4_controls_texts.json")
    vol.reload()
    cached_arts: dict[str, dict[str, Any]] = (
        json.loads(texts_ckpt.read_text(encoding="utf-8")) if texts_ckpt.exists() else {}
    )
    if cached_arts:
        print(f"[v4] Reusing saved untruncated artifacts from {texts_ckpt} for models={list(cached_arts.keys())}", flush=True)

    # --- Phase 1: Qwen3.5-4B (write/reuse all 3 artifact sets + read ALL 5 arms on 4B if 9B cached!) ---
    m4 = "Qwen/Qwen3.5-4B"
    m9 = "Qwen/Qwen3.5-9B"
    llm4, tok4, sha4 = _load_llm(m4)
    shas[m4] = sha4
    print(f"[v4] Loaded {m4} in {time.perf_counter()-t0:.1f}s", flush=True)

    if m4 in cached_arts:
        artifacts[m4] = cached_arts[m4]
        s4_outs = [artifacts[m4]["summary_untrunc"][d] for d in unique_docs]
        mu4_outs = [artifacts[m4]["mono_untrunc"]["|".join(tk)] for tk in unique_tuples]
        ms4_outs = [artifacts[m4]["mono_short"]["|".join(tk)] for tk in unique_tuples]
    else:
        s4_outs = _gen_batch(llm4, tok4, sum_pairs, max_tokens=1200)
        mu4_outs = _gen_batch(llm4, tok4, mono_untrunc_pairs, max_tokens=3000)
        ms4_outs = _gen_batch(llm4, tok4, mono_short_pairs, max_tokens=1500)
        artifacts[m4] = {
            "summary_untrunc": {d: o for d, o in zip(unique_docs, s4_outs)},
            "mono_untrunc": {"|".join(tk): o for tk, o in zip(unique_tuples, mu4_outs)},
            "mono_short": {"|".join(tk): o for tk, o in zip(unique_tuples, ms4_outs)},
        }

    s4_map = {d: o["text"] for d, o in zip(unique_docs, s4_outs)}
    mu4_map = {"|".join(tk): o["text"] for tk, o in zip(unique_tuples, mu4_outs)}
    ms4_map = {"|".join(tk): o["text"] for tk, o in zip(unique_tuples, ms4_outs)}

    _run_qa(llm4, tok4, m4, "LMF-Summary-Untrunc", _build_sum_ctxs(s4_map),
            sum(o["prompt_tokens"] + o["completion_tokens"] for o in s4_outs),
            sum(1 for o in s4_outs if o["hit_cap"]), len(s4_outs))
    _run_qa(llm4, tok4, m4, "Mono-Lattice-Untrunc", _build_mono_ctxs(mu4_map),
            sum(o["prompt_tokens"] + o["completion_tokens"] for o in mu4_outs),
            sum(1 for o in mu4_outs if o["hit_cap"]), len(mu4_outs))
    _run_qa(llm4, tok4, m4, "Mono-Lattice-Short", _build_mono_ctxs(ms4_map),
            sum(o["prompt_tokens"] + o["completion_tokens"] for o in ms4_outs),
            sum(1 for o in ms4_outs if o["hit_cap"]), len(ms4_outs))

    ran_4b_cross = False
    if m9 in cached_arts:
        artifacts[m9] = cached_arts[m9]
        s9_outs = [artifacts[m9]["summary_untrunc"][d] for d in unique_docs]
        mu9_outs = [artifacts[m9]["mono_untrunc"]["|".join(tk)] for tk in unique_tuples]
        ms9_outs = [artifacts[m9]["mono_short"]["|".join(tk)] for tk in unique_tuples]
        s9_map = {d: o["text"] for d, o in zip(unique_docs, s9_outs)}
        mu9_map = {"|".join(tk): o["text"] for tk, o in zip(unique_tuples, mu9_outs)}
        ms9_map = {"|".join(tk): o["text"] for tk, o in zip(unique_tuples, ms9_outs)}
        _run_qa(llm4, tok4, m4, "CrossSwap-Mono-9BWrite", _build_mono_ctxs(mu9_map),
                sum(o["prompt_tokens"] + o["completion_tokens"] for o in mu9_outs),
                sum(1 for o in mu9_outs if o["hit_cap"]), len(mu9_outs))
        _run_qa(llm4, tok4, m4, "CrossSwap-Sum-9BWrite", _build_sum_ctxs(s9_map),
                sum(o["prompt_tokens"] + o["completion_tokens"] for o in s9_outs),
                sum(1 for o in s9_outs if o["hit_cap"]), len(s9_outs))
        ran_4b_cross = True

    del llm4, tok4
    gc.collect()
    torch.cuda.empty_cache()

    # --- Phase 2: Qwen3.5-9B (write/reuse all 3 artifact sets + self-read QA + read 4B artifacts!) ---
    llm9, tok9, sha9 = _load_llm(m9)
    shas[m9] = sha9
    print(f"[v4] Loaded {m9} in {time.perf_counter()-t0:.1f}s", flush=True)

    if m9 not in artifacts:
        s9_outs = _gen_batch(llm9, tok9, sum_pairs, max_tokens=1200)
        mu9_outs = _gen_batch(llm9, tok9, mono_untrunc_pairs, max_tokens=3000)
        ms9_outs = _gen_batch(llm9, tok9, mono_short_pairs, max_tokens=1500)
        artifacts[m9] = {
            "summary_untrunc": {d: o for d, o in zip(unique_docs, s9_outs)},
            "mono_untrunc": {"|".join(tk): o for tk, o in zip(unique_tuples, mu9_outs)},
            "mono_short": {"|".join(tk): o for tk, o in zip(unique_tuples, ms9_outs)},
        }
        s9_map = {d: o["text"] for d, o in zip(unique_docs, s9_outs)}
        mu9_map = {"|".join(tk): o["text"] for tk, o in zip(unique_tuples, mu9_outs)}
        ms9_map = {"|".join(tk): o["text"] for tk, o in zip(unique_tuples, ms9_outs)}

    _run_qa(llm9, tok9, m9, "LMF-Summary-Untrunc", _build_sum_ctxs(s9_map),
            sum(o["prompt_tokens"] + o["completion_tokens"] for o in s9_outs),
            sum(1 for o in s9_outs if o["hit_cap"]), len(s9_outs))
    _run_qa(llm9, tok9, m9, "Mono-Lattice-Untrunc", _build_mono_ctxs(mu9_map),
            sum(o["prompt_tokens"] + o["completion_tokens"] for o in mu9_outs),
            sum(1 for o in mu9_outs if o["hit_cap"]), len(mu9_outs))
    _run_qa(llm9, tok9, m9, "Mono-Lattice-Short", _build_mono_ctxs(ms9_map),
            sum(o["prompt_tokens"] + o["completion_tokens"] for o in ms9_outs),
            sum(1 for o in ms9_outs if o["hit_cap"]), len(ms9_outs))
    # Cross-model swap: 4B-written read by 9B
    _run_qa(llm9, tok9, m9, "CrossSwap-Mono-4BWrite", _build_mono_ctxs(mu4_map),
            sum(o["prompt_tokens"] + o["completion_tokens"] for o in mu4_outs),
            sum(1 for o in mu4_outs if o["hit_cap"]), len(mu4_outs))
    _run_qa(llm9, tok9, m9, "CrossSwap-Sum-4BWrite", _build_sum_ctxs(s4_map),
            sum(o["prompt_tokens"] + o["completion_tokens"] for o in s4_outs),
            sum(1 for o in s4_outs if o["hit_cap"]), len(s4_outs))

    del llm9, tok9
    gc.collect()
    torch.cuda.empty_cache()

    # --- Phase 3: Reload Qwen3.5-4B only if not already evaluated ---
    if not ran_4b_cross:
        llm4b, tok4b, _ = _load_llm(m4)
        _run_qa(llm4b, tok4b, m4, "CrossSwap-Mono-9BWrite", _build_mono_ctxs(mu9_map),
                sum(o["prompt_tokens"] + o["completion_tokens"] for o in mu9_outs),
                sum(1 for o in mu9_outs if o["hit_cap"]), len(mu9_outs))
        _run_qa(llm4b, tok4b, m4, "CrossSwap-Sum-9BWrite", _build_sum_ctxs(s9_map),
                sum(o["prompt_tokens"] + o["completion_tokens"] for o in s9_outs),
                sum(1 for o in s9_outs if o["hit_cap"]), len(s9_outs))
        del llm4b, tok4b
        gc.collect()
        torch.cuda.empty_cache()

    # Exact McNemar + Holm contrasts within each reader model
    tests: dict[str, dict[str, Any]] = {}
    for m_id in (m4, m9):
        def _vec(arm: str) -> list[bool]:
            return [r["correct_allowed"] for r in rows_out[m_id][arm] if r["answerable"]]

        swap_m = "CrossSwap-Mono-9BWrite" if m_id == m4 else "CrossSwap-Mono-4BWrite"
        swap_s = "CrossSwap-Sum-9BWrite" if m_id == m4 else "CrossSwap-Sum-4BWrite"
        raw_p = {
            "sum_untrunc_vs_mono_untrunc": _mcnemar_exact(_vec("LMF-Summary-Untrunc"), _vec("Mono-Lattice-Untrunc")),
            "mono_untrunc_vs_mono_short": _mcnemar_exact(_vec("Mono-Lattice-Untrunc"), _vec("Mono-Lattice-Short")),
            "mono_self_vs_mono_cross_writer": _mcnemar_exact(_vec("Mono-Lattice-Untrunc"), _vec(swap_m)),
            "sum_self_vs_sum_cross_writer": _mcnemar_exact(_vec("LMF-Summary-Untrunc"), _vec(swap_s)),
        }
        tests[m_id] = {"p_raw": {k: round(v, 8) for k, v in raw_p.items()}, "p_holm": _holm(raw_p)}

    summary = {
        "protocol": "exp2_v4_multihop_controls_h100_bf16",
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": str(torch.__version__),
        "vllm_version": str(getattr(vllm, "__version__", "unknown")),
        "commit_shas": shas,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "multihop_rag_meta": mh_meta,
        "arms": arms_summary,
        "tests": tests,
    }
    Path("/vol/results").mkdir(parents=True, exist_ok=True)
    Path("/vol/results/exp2_v4_controls_h100_bf16.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Path("/vol/results/exp2_v4_controls_rows.json").write_text(json.dumps(rows_out), encoding="utf-8")
    Path("/vol/results/exp2_v4_controls_texts.json").write_text(json.dumps(artifacts), encoding="utf-8")
    vol.commit()
    return summary, rows_out, artifacts


@app.local_entrypoint()
def main() -> None:
    summary, rows_out, artifacts = run_v4_controls_remote.remote()
    res_dir = LOCAL_ROOT / "experiments" / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "exp2_v4_controls_h100_bf16.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (res_dir / "exp2_v4_controls_rows.json").write_text(json.dumps(rows_out), encoding="utf-8")
    (res_dir / "exp2_v4_controls_texts.json").write_text(json.dumps(artifacts), encoding="utf-8")
    print("Saved v4 control JSONs to", res_dir)
