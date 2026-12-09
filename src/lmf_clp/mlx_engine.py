"""Local Apple Silicon MLX inference wrapper with token, latency, logprob, and snapshot tracking."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .store import CostRecord


@dataclass(frozen=True)
class GenerationOutput:
    text: str
    mean_logprob: float
    mean_entropy: float
    cost: CostRecord


def resolve_hf_commit_sha(model_id: str) -> str:
    """Resolve the exact cached Hugging Face Hub snapshot commit SHA for reproducibility."""
    safe_dir = "models--" + model_id.replace("/", "--")
    ref_file = Path.home() / ".cache" / "huggingface" / "hub" / safe_dir / "refs" / "main"
    if ref_file.exists():
        return ref_file.read_text(encoding="utf-8").strip()
    return "unpinned"


class LocalMlxGenerator:
    """Greedy deterministic MLX generator recording exact token counts, logprobs, and entropies."""

    def __init__(self, model_id: str = "mlx-community/Qwen3.5-4B-4bit") -> None:
        import mlx.core as mx
        from mlx_lm import load
        from mlx_lm.generate import generate_step
        from mlx_lm.utils import maybe_set_recommended_wired_limit

        self._mx = mx
        self._generate_step = generate_step
        self.model_id = model_id
        self.model, self.tokenizer = load(model_id)
        maybe_set_recommended_wired_limit()
        self.eos_ids = set(int(t) for t in (getattr(self.tokenizer, "eos_token_ids", None) or [self.tokenizer.eos_token_id]))
        self.commit_sha = resolve_hf_commit_sha(model_id)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 210,
        compute_entropy: bool = False,
    ) -> GenerationOutput:
        mx = self._mx
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                formatted = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                formatted = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            formatted = f"{system_prompt}\n\n{user_prompt}\n"

        prompt_ids = list(self.tokenizer.encode(formatted, add_special_tokens=False))
        prompt_arr = mx.array(prompt_ids)

        t0 = time.perf_counter()
        out_tokens: list[int] = []
        lazy_stats: list = []

        for token, logprobs in self._generate_step(prompt_arr, self.model, max_tokens=max_tokens):
            tok = int(token)
            if tok in self.eos_ids:
                break
            out_tokens.append(tok)
            if compute_entropy:
                probs = mx.exp(logprobs)
                # Keep lazy during generation so the Metal GPU pipeline never stalls per token
                lazy_stats.append(mx.stack([logprobs[tok], -(probs * logprobs).sum()]))

        evaluated = mx.stack(lazy_stats).tolist() if lazy_stats else []
        wall_ms = (time.perf_counter() - t0) * 1000.0
        text = self.tokenizer.decode(out_tokens)
        if evaluated:
            mean_lp = sum(r[0] for r in evaluated) / len(evaluated)
            mean_ent = sum(r[1] for r in evaluated) / len(evaluated)
        else:
            mean_lp, mean_ent = 0.0, 0.0

        return GenerationOutput(
            text=text,
            mean_logprob=round(float(mean_lp), 4),
            mean_entropy=round(float(mean_ent), 4),
            cost=CostRecord(
                prompt_tokens=len(prompt_ids),
                completion_tokens=len(out_tokens),
                wall_ms=round(wall_ms, 2),
            ),
        )
