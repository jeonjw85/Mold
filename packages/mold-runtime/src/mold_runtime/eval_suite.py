"""Automated Evaluation & Regression Suite: Perplexity, Bits-Per-Byte, Log-Likelihood MCQ,
and Checkpoint-to-Checkpoint Regression Comparison.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from pydantic import BaseModel, Field
from safetensors.torch import load_model
from tokenizers import pre_tokenizers

from mold_core.ir import ArchitectureSpec
from mold_runtime.data import SAMPLE_CORPUS_DOCS
from mold_runtime.tokenizer import load_tokenizer
from mold_runtime.train import (
    instantiate_model_from_spec,
    release_device_memory,
    resolve_device,
)

_BYTE_LEVEL_ALPHABET = frozenset(pre_tokenizers.ByteLevel.alphabet())


def _exact_scored_token_bytes(
    tokenizer: Any, token_ids: list[int], raw_tokens: list[str]
) -> int:
    """Compute exact UTF-8 byte count of scored tokens without U+FFFD multibyte inflation."""
    special_ids = set(tokenizer.get_added_tokens_decoder().keys())
    byte_count = 0
    is_byte_level = True
    for tid, raw in zip(token_ids, raw_tokens, strict=True):
        if tid in special_ids:
            byte_count += len(raw.encode("utf-8"))
        elif raw and all(ch in _BYTE_LEVEL_ALPHABET for ch in raw):
            # Byte-Level BPE maps every raw UTF-8 byte 1-to-1 to a symbol in the 256-char alphabet
            byte_count += len(raw)
        else:
            is_byte_level = False
            break
    if is_byte_level:
        return max(1, byte_count)
    return max(1, len(tokenizer.decode(token_ids, skip_special_tokens=False).encode("utf-8")))


class McqItem(BaseModel):
    id: str
    prompt: str
    choices: list[str] = Field(min_length=2)
    answer_idx: int = Field(ge=0)


class McqItemResult(BaseModel):
    id: str
    predicted_idx: int
    answer_idx: int
    correct: bool
    choice_scores: list[float]


class EvalReport(BaseModel):
    checkpoint_dir: str
    architecture_name: str
    device: str
    eval_tokens: int
    eval_bytes: int
    cross_entropy_loss: float
    perplexity: float
    bits_per_byte: float
    mcq_accuracy: float
    mcq_correct: int
    mcq_total: int
    mcq_results: list[McqItemResult] = Field(default_factory=list)
    elapsed_sec: float


class RegressionComparison(BaseModel):
    base_checkpoint: str
    candidate_checkpoint: str
    base_perplexity: float
    candidate_perplexity: float
    perplexity_delta: float
    base_bpb: float
    candidate_bpb: float
    bpb_delta: float
    base_mcq_accuracy: float
    candidate_mcq_accuracy: float
    mcq_accuracy_delta: float
    improved_perplexity: bool
    regressed: bool


DEFAULT_MCQ_BENCHMARK: list[McqItem] = [
    McqItem(
        id="mla-kv",
        prompt="Multi-Head Latent Attention reduces KV cache by compressing keys and values into ",
        choices=[
            "a low-rank latent vector.",
            "an uncompressed vocabulary table.",
            "a random Gaussian dropout mask.",
        ],
        answer_idx=0,
    ),
    McqItem(
        id="causal-attn",
        prompt="In causal self-attention, each token attends only to ",
        choices=[
            "future tokens after the current position.",
            "previous tokens so prediction remains autoregressive.",
            "the final layer norm weight vector.",
        ],
        answer_idx=1,
    ),
    McqItem(
        id="moe-routing",
        prompt="Mixture-of-Experts reduces active FLOPs per token by ",
        choices=[
            "activating only the top-k experts via a router.",
            "removing all feed-forward layers completely.",
            "doubling the embedding dimension.",
        ],
        answer_idx=0,
    ),
    McqItem(
        id="ko-lm",
        prompt="생성형 언어 모델은 이전 토큰들의 문맥을 바탕으로 ",
        choices=[
            "다음 토큰의 확률 분포를 예측한다.",
            "하드 디스크의 파티션을 포맷한다.",
            "네트워크 포트를 임의로 닫는다.",
        ],
        answer_idx=0,
    ),
]


@torch.no_grad()
def evaluate_checkpoint(
    checkpoint_dir: str | Path,
    eval_texts: list[str] | None = None,
    mcq_items: list[McqItem] | None = None,
    device_pref: Literal["auto", "cuda", "mps", "cpu"] = "auto",
) -> EvalReport:
    """Evaluate a Mold checkpoint on Perplexity, Bits-Per-Byte, and Log-Likelihood MCQ."""
    t0 = time.perf_counter()
    ckpt = Path(checkpoint_dir)
    for required in ("config.json", "model.safetensors", "tokenizer.json"):
        if not (ckpt / required).is_file():
            raise FileNotFoundError(f"Checkpoint is missing required file '{required}': {ckpt}")
    spec = ArchitectureSpec.from_json_file(ckpt / "config.json")
    tokenizer = load_tokenizer(ckpt / "tokenizer.json")
    device = resolve_device(device_pref)

    model, _ = instantiate_model_from_spec(spec)
    load_model(model, str(ckpt / "model.safetensors"))
    model = model.to(device)
    model.eval()

    try:
        texts = eval_texts or SAMPLE_CORPUS_DOCS
        total_nll = 0.0
        total_tokens = 0
        total_bytes = 0

        for doc in texts:
            enc = tokenizer.encode(doc)
            ids = enc.ids[: spec.max_seq_len]
            raw_toks = enc.tokens[: spec.max_seq_len]
            if len(ids) < 2:
                continue
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            logits, _ = model(x)
            nll = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="sum")
            total_nll += float(nll.item())
            total_tokens += len(ids) - 1
            total_bytes += _exact_scored_token_bytes(tokenizer, ids[1:], raw_toks[1:])

        ce_loss = total_nll / max(1, total_tokens)
        if not math.isfinite(ce_loss):
            raise RuntimeError(
                "Evaluation produced non-finite cross-entropy loss (NaN/Inf). "
                "Check checkpoint weights."
            )
        perplexity = math.exp(min(ce_loss, 50.0))
        bits_per_byte = (total_nll / math.log(2.0)) / max(1, total_bytes)

        # Zero-shot length-normalized log-likelihood MCQ evaluation (lm-eval standard)
        items = mcq_items or DEFAULT_MCQ_BENCHMARK
        mcq_results: list[McqItemResult] = []
        correct_count = 0

        for item in items:
            if item.answer_idx >= len(item.choices):
                raise ValueError(
                    f"MCQ item '{item.id}' answer_idx={item.answer_idx} "
                    f"out of range for {len(item.choices)} choices."
                )
            p_ids = tokenizer.encode(item.prompt).ids
            scores: list[float] = []
            for choice in item.choices:
                c_ids = tokenizer.encode(choice).ids
                if not c_ids:
                    scores.append(-1e9)
                    continue
                # Left-truncate long prompts so candidate tokens fit in max_seq_len
                max_prompt_len = max(0, spec.max_seq_len - len(c_ids))
                p_kept = p_ids[-max_prompt_len:] if max_prompt_len > 0 else []
                full = (p_kept + c_ids)[: spec.max_seq_len]
                if len(full) < 2:
                    scores.append(-1e9)
                    continue
                start = max(0, len(p_kept) - 1)
                if start >= len(full) - 1:
                    scores.append(-1e9)
                    continue
                x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([full[1:]], dtype=torch.long, device=device)
                logits, _ = model(x)
                lp = F.log_softmax(logits.float(), dim=-1)
                tok_lp = lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)[0]
                comp_lp = tok_lp[start:]
                # Length-normalized mean log-likelihood strictly over completion tokens
                score = float(comp_lp.mean().item())
                scores.append(round(score, 4))

            pred = max(range(len(scores)), key=lambda i: scores[i])
            is_correct = pred == item.answer_idx
            if is_correct:
                correct_count += 1
            mcq_results.append(
                McqItemResult(
                    id=item.id,
                    predicted_idx=pred,
                    answer_idx=item.answer_idx,
                    correct=is_correct,
                    choice_scores=scores,
                )
            )
    finally:
        del model
        release_device_memory()

    accuracy = correct_count / max(1, len(items))
    return EvalReport(
        checkpoint_dir=str(ckpt.resolve()),
        architecture_name=spec.name,
        device=str(device),
        eval_tokens=total_tokens,
        eval_bytes=total_bytes,
        cross_entropy_loss=round(ce_loss, 5),
        perplexity=round(perplexity, 3),
        bits_per_byte=round(bits_per_byte, 4),
        mcq_accuracy=round(accuracy, 4),
        mcq_correct=correct_count,
        mcq_total=len(items),
        mcq_results=mcq_results,
        elapsed_sec=round(time.perf_counter() - t0, 2),
    )


def compare_checkpoints(
    base_checkpoint: str | Path,
    candidate_checkpoint: str | Path,
    eval_texts: list[str] | None = None,
    mcq_items: list[McqItem] | None = None,
    device_pref: Literal["auto", "cuda", "mps", "cpu"] = "auto",
) -> RegressionComparison:
    """Run paired evaluation on two checkpoints and detect perplexity/accuracy regressions."""
    base_rep = evaluate_checkpoint(base_checkpoint, eval_texts, mcq_items, device_pref)
    cand_rep = evaluate_checkpoint(candidate_checkpoint, eval_texts, mcq_items, device_pref)

    ppl_delta = round(cand_rep.perplexity - base_rep.perplexity, 3)
    bpb_delta = round(cand_rep.bits_per_byte - base_rep.bits_per_byte, 4)
    acc_delta = round(cand_rep.mcq_accuracy - base_rep.mcq_accuracy, 4)

    improved_ppl = cand_rep.perplexity < base_rep.perplexity
    regressed = cand_rep.perplexity > base_rep.perplexity * 1.05 or acc_delta < -0.05

    return RegressionComparison(
        base_checkpoint=base_rep.checkpoint_dir,
        candidate_checkpoint=cand_rep.checkpoint_dir,
        base_perplexity=base_rep.perplexity,
        candidate_perplexity=cand_rep.perplexity,
        perplexity_delta=ppl_delta,
        base_bpb=base_rep.bits_per_byte,
        candidate_bpb=cand_rep.bits_per_byte,
        bpb_delta=bpb_delta,
        base_mcq_accuracy=base_rep.mcq_accuracy,
        candidate_mcq_accuracy=cand_rep.mcq_accuracy,
        mcq_accuracy_delta=acc_delta,
        improved_perplexity=improved_ppl,
        regressed=regressed,
    )
