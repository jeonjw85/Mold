"""Interactive generation playground with per-token logprob, entropy, and Top-K inspection."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel
from safetensors.torch import load_model

from mold_core.ir import ArchitectureSpec
from mold_runtime.tokenizer import EOS_TOKEN, load_tokenizer
from mold_runtime.train import (
    instantiate_model_from_spec,
    release_device_memory,
    resolve_device,
)


class TokenCandidate(BaseModel):
    token_id: int
    text: str
    prob: float
    logprob: float


class GeneratedTokenStats(BaseModel):
    token_id: int
    text: str
    prob: float
    logprob: float
    entropy: float
    top_candidates: list[TokenCandidate]


class GenerationResult(BaseModel):
    prompt: str
    generated_text: str
    full_text: str
    tokens: list[GeneratedTokenStats]
    device: str
    tokens_per_sec: float


@torch.no_grad()
def generate_with_logprobs(
    checkpoint_dir: str | Path,
    prompt: str,
    max_new_tokens: int = 48,
    temperature: float = 0.8,
    top_k: int = 20,
    top_candidates_k: int = 5,
    device_pref: Literal["auto", "cuda", "mps", "cpu"] = "auto",
    seed: int | None = None,
) -> GenerationResult:
    """Decode autoregressively from a checkpoint and capture per-token logprob & entropy."""
    ckpt = Path(checkpoint_dir)
    for required in ("config.json", "model.safetensors", "tokenizer.json"):
        if not (ckpt / required).is_file():
            raise FileNotFoundError(f"Checkpoint is missing required file '{required}': {ckpt}")
    spec = ArchitectureSpec.from_json_file(ckpt / "config.json")
    tokenizer = load_tokenizer(ckpt / "tokenizer.json")
    eos_id = tokenizer.token_to_id(EOS_TOKEN)

    device = resolve_device(device_pref)
    model, _ = instantiate_model_from_spec(spec)
    load_model(model, str(ckpt / "model.safetensors"))
    model = model.to(device)
    model.eval()

    if seed is not None:
        torch.manual_seed(seed)

    enc = tokenizer.encode(prompt)
    prompt_ids = enc.ids or [0]
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    stats: list[GeneratedTokenStats] = []
    gen_ids: list[int] = []
    t0 = time.perf_counter()

    try:
        for _ in range(max_new_tokens):
            idx_cond = input_ids[:, -spec.max_seq_len :]
            logits, _ = model(idx_cond)
            last_logits = logits[0, -1, :].float()
            if not torch.isfinite(last_logits).all():
                raise RuntimeError(
                    "Model produced non-finite logits (NaN/Inf). "
                    "Checkpoint weights may have diverged during training."
                )

            # Full-vocab distribution for true Shannon entropy (use T=1.0 for greedy mode)
            eval_temp = 1.0 if temperature <= 0.01 else temperature
            scaled = last_logits / eval_temp
            full_log_probs = F.log_softmax(scaled, dim=-1)
            full_probs = full_log_probs.exp()
            entropy_nats = -(full_probs * full_log_probs).sum().item()
            if not math.isfinite(entropy_nats):
                entropy_nats = 0.0
            entropy_bits = max(0.0, entropy_nats / math.log(2.0))

            # Active sampling distribution (top-k renormalized so reported probs match sampling)
            if temperature <= 0.01:
                active_log_probs = full_log_probs
                active_probs = full_probs
                next_id = int(torch.argmax(last_logits).item())
            else:
                sample_logits = scaled.clone()
                if top_k > 0 and top_k < sample_logits.size(-1):
                    thresh = torch.topk(sample_logits, top_k).values[-1]
                    sample_logits[sample_logits < thresh] = float("-inf")
                active_log_probs = F.log_softmax(sample_logits, dim=-1)
                active_probs = active_log_probs.exp()
                next_id = int(torch.multinomial(active_probs, num_samples=1).item())

            # Top-K candidates for debugger bar chart (from active sampling distribution)
            cand_k = min(top_candidates_k, active_probs.size(-1))
            if temperature > 0.01 and top_k > 0:
                cand_k = min(cand_k, top_k)
            cand_probs, cand_ids = torch.topk(active_probs, cand_k)
            candidates = [
                TokenCandidate(
                    token_id=int(tid),
                    text=tokenizer.decode([int(tid)], skip_special_tokens=False),
                    prob=round(float(p), 5),
                    logprob=round(float(active_log_probs[int(tid)]), 4),
                )
                for p, tid in zip(cand_probs.tolist(), cand_ids.tolist(), strict=True)
            ]

            chosen_prob = float(active_probs[next_id].item())
            chosen_logprob = float(active_log_probs[next_id].item())
            tok_text = tokenizer.decode([next_id], skip_special_tokens=False)

            stats.append(
                GeneratedTokenStats(
                    token_id=next_id,
                    text=tok_text,
                    prob=round(chosen_prob, 5),
                    logprob=round(chosen_logprob, 4),
                    entropy=round(entropy_bits, 3),
                    top_candidates=candidates,
                )
            )
            gen_ids.append(next_id)
            input_ids = torch.cat(
                [input_ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1
            )
            if eos_id is not None and next_id == eos_id:
                break
    finally:
        del model
        release_device_memory()

    elapsed = max(1e-6, time.perf_counter() - t0)
    generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    return GenerationResult(
        prompt=prompt,
        generated_text=generated_text,
        full_text=prompt + generated_text,
        tokens=stats,
        device=str(device),
        tokens_per_sec=round(len(gen_ids) / elapsed, 1),
    )
