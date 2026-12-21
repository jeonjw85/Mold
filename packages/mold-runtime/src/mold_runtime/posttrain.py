"""Post-training plugin: SFT (prompt-masked), DPO (preference), and GRPO (RLVR).

Works on any Mold checkpoint (from-scratch OR Hugging Face imported), with optional
native LoRA adaptation that saves both the delta adapter and a merged standard checkpoint.
"""

from __future__ import annotations

import copy
import json
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field
from safetensors.torch import load_model, save_model
from tokenizers import Tokenizer

from mold_core.ir import ArchitectureSpec
from mold_runtime.export import DEFAULT_MOLD_CHAT_TEMPLATE
from mold_runtime.lora import LoraConfig, LoraSummary, inject_lora, merge_lora, save_lora_adapter
from mold_runtime.tokenizer import EOS_TOKEN, load_tokenizer
from mold_runtime.train import (
    instantiate_model_from_spec,
    release_device_memory,
    resolve_device,
    resolve_precision,
)


class SftExample(BaseModel):
    prompt: str
    response: str


class DpoExample(BaseModel):
    prompt: str
    chosen: str
    rejected: str


class GrpoPrompt(BaseModel):
    prompt: str
    expected_substring: str | None = None


class PostTrainStepMetric(BaseModel):
    step: int
    loss: float
    aux_metric: float = 0.0  # DPO reward margin or GRPO mean reward
    kl_div: float | None = None


class PostTrainResult(BaseModel):
    method: Literal["sft", "dpo", "grpo"]
    checkpoint_dir: str
    adapter_dir: str | None = None
    device: str
    precision: str = "fp32"
    steps_completed: int
    initial_loss: float
    final_loss: float
    final_aux_metric: float
    lora: LoraSummary | None = None
    elapsed_sec: float
    metrics: list[PostTrainStepMetric] = Field(default_factory=list)


SAMPLE_SFT_DATA: list[SftExample] = [
    SftExample(
        prompt="Q: What does MLA compress?\nA: ",
        response="MLA compresses keys and values into a low-rank latent vector.",
    ),
    SftExample(
        prompt="Q: Why use RoPE?\nA: ",
        response="RoPE encodes relative token positions cleanly via rotary transformations.",
    ),
    SftExample(
        prompt="질문: 생성형 언어 모델은 무엇을 예측하나요?\n답변: ",
        response="이전 토큰들의 문맥을 바탕으로 다음 토큰의 확률 분포를 예측합니다.",
    ),
]

SAMPLE_DPO_DATA: list[DpoExample] = [
    DpoExample(
        prompt="Q: What does MLA compress?\nA: ",
        chosen="MLA compresses keys and values into a low-rank latent vector to shrink KV cache.",
        rejected="MLA removes embeddings and replaces them with random noise.",
    ),
    DpoExample(
        prompt="Q: What is MoE?\nA: ",
        chosen="Mixture-of-Experts activates only the top-k experts per token via a router.",
        rejected="MoE runs every weight twice without routing.",
    ),
]

SAMPLE_GRPO_PROMPTS: list[GrpoPrompt] = [
    GrpoPrompt(prompt="Q: Define MLA.\nA: ", expected_substring="latent"),
    GrpoPrompt(prompt="Q: Define RoPE.\nA: ", expected_substring="position"),
]


def _load_base_checkpoint(
    checkpoint_dir: Path, device: torch.device
) -> tuple[nn.Module, ArchitectureSpec, str, Tokenizer, Path]:
    for required in ("config.json", "model.safetensors", "tokenizer.json"):
        if not (checkpoint_dir / required).is_file():
            raise FileNotFoundError(
                f"Checkpoint is missing required file '{required}': {checkpoint_dir}"
            )
    spec = ArchitectureSpec.from_json_file(checkpoint_dir / "config.json")
    tok_path = checkpoint_dir / "tokenizer.json"
    tokenizer = load_tokenizer(tok_path)
    model, model_py = instantiate_model_from_spec(spec)
    load_model(model, str(checkpoint_dir / "model.safetensors"))
    model = model.to(device)
    return model, spec, model_py, tokenizer, tok_path


def _save_posttrained_checkpoint(
    out_dir: Path,
    model: nn.Module,
    spec: ArchitectureSpec,
    model_py: str,
    tok_path: Path,
    lora_cfg: LoraConfig | None,
    method: str,
    step: int,
    final_loss: float,
    src_ckpt_dir: Path | None = None,
    chat_template: str | None = None,
) -> tuple[Path, Path | None]:
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir: Path | None = None
    if lora_cfg is not None:
        adapter_dir = save_lora_adapter(model, lora_cfg, out_dir / "lora_adapter")
        merge_lora(model)

    ckpt_dir = out_dir / "checkpoint-final"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_model(model, str(ckpt_dir / "model.safetensors"))
    spec.save_json(ckpt_dir / "config.json")
    (ckpt_dir / "model.py").write_text(model_py, encoding="utf-8")
    (ckpt_dir / "tokenizer.json").write_bytes(tok_path.read_bytes())

    # Persist chat template so GGUF export automatically embeds `tokenizer.chat_template`
    resolved_tmpl: str | None = None
    if chat_template is not None and chat_template.strip():
        stripped = chat_template.strip()
        if stripped.lower() == "default":
            resolved_tmpl = DEFAULT_MOLD_CHAT_TEMPLATE
        elif Path(stripped).is_file():
            resolved_tmpl = Path(stripped).read_text(encoding="utf-8")
        else:
            resolved_tmpl = chat_template
    elif src_ckpt_dir is not None and (src_ckpt_dir / "chat_template.jinja").is_file():
        resolved_tmpl = (src_ckpt_dir / "chat_template.jinja").read_text(encoding="utf-8")

    if resolved_tmpl is not None:
        (ckpt_dir / "chat_template.jinja").write_text(resolved_tmpl, encoding="utf-8")
    if src_ckpt_dir is not None and (src_ckpt_dir / "tokenizer_config.json").is_file():
        (ckpt_dir / "tokenizer_config.json").write_bytes(
            (src_ckpt_dir / "tokenizer_config.json").read_bytes()
        )

    state = {
        "step": step,
        "tokens_seen": 0,
        "last_loss": final_loss,
        "architecture_name": spec.name,
        "stage": method,
    }
    (ckpt_dir / "train_state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return ckpt_dir, adapter_dir


def _resolve_amp(
    precision: Literal["auto", "bf16", "fp16", "fp32"], device: torch.device
) -> tuple[str, torch.dtype | None, torch.amp.GradScaler | None]:
    eff = resolve_precision(precision, device)
    amp_dtype: torch.dtype | None = None
    if eff == "bf16" and device.type in ("cuda", "cpu", "mps"):
        amp_dtype = torch.bfloat16
    elif eff == "fp16" and device.type == "cuda":
        amp_dtype = torch.float16
    scaler = torch.amp.GradScaler("cuda") if (eff == "fp16" and device.type == "cuda") else None
    return eff, amp_dtype, scaler


def _sequence_completion_logprob(
    model: nn.Module,
    prompt_ids: list[int],
    completion_ids: list[int],
    max_seq_len: int,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> torch.Tensor | None:
    """Sum of log-probabilities strictly over completion tokens (None if truncated away)."""
    if not completion_ids:
        return None
    full = (prompt_ids + completion_ids)[:max_seq_len]
    if len(full) < 2:
        return None
    start = max(0, len(prompt_ids) - 1)
    # Prompt filled or exceeded max_seq_len so 0 completion tokens survived truncation
    if start >= len(full) - 1:
        return None
    x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    y = torch.tensor([full[1:]], dtype=torch.long, device=device)
    if amp_dtype is not None:
        with torch.autocast(device_type=device.type, dtype=amp_dtype):
            logits, _ = model(x)
    else:
        logits, _ = model(x)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_lp = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)[0]
    comp_lp = token_lp[start:]
    if comp_lp.numel() == 0:
        return None
    return comp_lp.sum()


def run_sft(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    examples: list[SftExample] | None = None,
    max_steps: int = 20,
    lr: float = 5e-4,
    lora: LoraConfig | None = None,
    device_pref: Literal["auto", "cuda", "mps", "cpu"] = "auto",
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto",
    grad_accum_steps: int = 1,
    activation_checkpointing: bool = False,
    stop_event: threading.Event | None = None,
    chat_template: str | None = None,
) -> PostTrainResult:
    """Run prompt-masked Supervised Fine-Tuning (SFT) with BF16, grad accum, and optional LoRA."""
    t0 = time.perf_counter()
    device = resolve_device(device_pref)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    eff_precision, amp_dtype, scaler = _resolve_amp(precision, device)
    accum_steps = max(1, int(grad_accum_steps))

    ckpt_path = Path(checkpoint_dir)
    model, spec, model_py, tokenizer, tok_path = _load_base_checkpoint(ckpt_path, device)
    if activation_checkpointing and hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing(True)
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    data = examples or SAMPLE_SFT_DATA

    lora_summary = inject_lora(model, lora) if lora is not None else None
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters found. Check LoRA target_modules.")
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    metrics: list[PostTrainStepMetric] = []
    data_cursor = 0
    try:
        model.train()
        for step in range(1, max_steps + 1):
            if stop_event is not None and stop_event.is_set():
                break
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            valid_micros = 0

            for _ in range(accum_steps):
                ex = data[data_cursor % len(data)]
                data_cursor += 1
                p_ids = tokenizer.encode(ex.prompt).ids
                r_ids = tokenizer.encode(ex.response).ids + (
                    [eos_id] if eos_id is not None else []
                )
                if not r_ids:
                    continue
                full = (p_ids + r_ids)[: spec.max_seq_len]
                if len(full) < 2:
                    continue
                mask_until = max(0, len(p_ids) - 1)
                if mask_until >= len(full) - 1:
                    continue

                x = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                y = torch.tensor([full[1:]], dtype=torch.long, device=device)
                if mask_until > 0:
                    y[:, :mask_until] = -100

                if amp_dtype is not None:
                    with torch.autocast(device_type=device.type, dtype=amp_dtype):
                        logits, _ = model(x)
                        loss = F.cross_entropy(
                            logits.float().view(-1, logits.size(-1)),
                            y.view(-1),
                            ignore_index=-100,
                        )
                else:
                    logits, _ = model(x)
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100
                    )

                loss_val = float(loss.item())
                if not math.isfinite(loss_val):
                    raise RuntimeError(
                        f"SFT diverged at step {step}: non-finite loss ({loss_val}). "
                        "Try lowering learning rate."
                    )
                scaled = loss / accum_steps
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                accum_loss += loss_val
                valid_micros += 1

            if valid_micros == 0:
                continue
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            metrics.append(
                PostTrainStepMetric(step=step, loss=round(accum_loss / valid_micros, 5))
            )

        final_loss = metrics[-1].loss if metrics else 0.0
        saved_ckpt, adapter_dir = _save_posttrained_checkpoint(
            Path(output_dir),
            model,
            spec,
            model_py,
            tok_path,
            lora,
            "sft",
            len(metrics),
            final_loss,
            src_ckpt_dir=ckpt_path,
            chat_template=chat_template,
        )
    finally:
        del optimizer, model
        release_device_memory()
    return PostTrainResult(
        method="sft",
        checkpoint_dir=str(saved_ckpt.resolve()),
        adapter_dir=str(adapter_dir.resolve()) if adapter_dir else None,
        device=str(device),
        precision=eff_precision,
        steps_completed=len(metrics),
        initial_loss=metrics[0].loss if metrics else 0.0,
        final_loss=final_loss,
        final_aux_metric=0.0,
        lora=lora_summary,
        elapsed_sec=round(time.perf_counter() - t0, 2),
        metrics=metrics,
    )


def run_dpo(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    examples: list[DpoExample] | None = None,
    beta: float = 0.1,
    max_steps: int = 20,
    lr: float = 2e-4,
    lora: LoraConfig | None = None,
    device_pref: Literal["auto", "cuda", "mps", "cpu"] = "auto",
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto",
    grad_accum_steps: int = 1,
    activation_checkpointing: bool = False,
    stop_event: threading.Event | None = None,
) -> PostTrainResult:
    """Run Direct Preference Optimization (DPO) against a frozen reference policy."""
    t0 = time.perf_counter()
    device = resolve_device(device_pref)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    eff_precision, amp_dtype, scaler = _resolve_amp(precision, device)
    accum_steps = max(1, int(grad_accum_steps))

    ckpt_path = Path(checkpoint_dir)
    model, spec, model_py, tokenizer, tok_path = _load_base_checkpoint(ckpt_path, device)
    if activation_checkpointing and hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing(True)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    data = examples or SAMPLE_DPO_DATA

    lora_summary = inject_lora(model, lora) if lora is not None else None
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters found. Check LoRA target_modules.")
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    metrics: list[PostTrainStepMetric] = []
    data_cursor = 0
    try:
        # Keep policy in eval() mode during DPO so dropout matches frozen ref_model
        model.eval()
        for step in range(1, max_steps + 1):
            if stop_event is not None and stop_event.is_set():
                break
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_margin = 0.0
            valid_micros = 0

            for _ in range(accum_steps):
                ex = data[data_cursor % len(data)]
                data_cursor += 1
                p_ids = tokenizer.encode(ex.prompt).ids
                c_ids = tokenizer.encode(ex.chosen).ids + (
                    [eos_id] if eos_id is not None else []
                )
                r_ids = tokenizer.encode(ex.rejected).ids + (
                    [eos_id] if eos_id is not None else []
                )

                pi_chosen = _sequence_completion_logprob(
                    model, p_ids, c_ids, spec.max_seq_len, device, amp_dtype=amp_dtype
                )
                pi_rejected = _sequence_completion_logprob(
                    model, p_ids, r_ids, spec.max_seq_len, device, amp_dtype=amp_dtype
                )
                if pi_chosen is None or pi_rejected is None:
                    continue
                with torch.no_grad():
                    ref_chosen = _sequence_completion_logprob(
                        ref_model, p_ids, c_ids, spec.max_seq_len, device, amp_dtype=amp_dtype
                    )
                    ref_rejected = _sequence_completion_logprob(
                        ref_model, p_ids, r_ids, spec.max_seq_len, device, amp_dtype=amp_dtype
                    )
                if ref_chosen is None or ref_rejected is None:
                    continue

                chosen_reward = beta * (pi_chosen - ref_chosen)
                rejected_reward = beta * (pi_rejected - ref_rejected)
                margin = chosen_reward - rejected_reward
                loss = -F.logsigmoid(margin)
                loss_val = float(loss.item())
                if not math.isfinite(loss_val):
                    raise RuntimeError(
                        f"DPO diverged at step {step}: non-finite loss ({loss_val}). "
                        "Try lowering learning rate or beta."
                    )
                scaled = loss / accum_steps
                if scaler is not None:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                accum_loss += loss_val
                accum_margin += float(margin.item())
                valid_micros += 1

            if valid_micros == 0:
                continue
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            metrics.append(
                PostTrainStepMetric(
                    step=step,
                    loss=round(accum_loss / valid_micros, 5),
                    aux_metric=round(accum_margin / valid_micros, 4),
                )
            )

        final_loss = metrics[-1].loss if metrics else 0.0
        final_margin = metrics[-1].aux_metric if metrics else 0.0
        saved_ckpt, adapter_dir = _save_posttrained_checkpoint(
            Path(output_dir),
            model,
            spec,
            model_py,
            tok_path,
            lora,
            "dpo",
            len(metrics),
            final_loss,
            src_ckpt_dir=ckpt_path,
        )
    finally:
        del optimizer, ref_model, model
        release_device_memory()
    return PostTrainResult(
        method="dpo",
        checkpoint_dir=str(saved_ckpt.resolve()),
        adapter_dir=str(adapter_dir.resolve()) if adapter_dir else None,
        device=str(device),
        precision=eff_precision,
        steps_completed=len(metrics),
        initial_loss=metrics[0].loss if metrics else 0.0,
        final_loss=final_loss,
        final_aux_metric=final_margin,
        lora=lora_summary,
        elapsed_sec=round(time.perf_counter() - t0, 2),
        metrics=metrics,
    )


def _default_verifiable_reward(prompt_obj: GrpoPrompt, completion: str) -> float:
    score = 0.0
    text = completion.strip()
    if len(text) >= 6:
        score += 0.3
    if prompt_obj.expected_substring and prompt_obj.expected_substring.lower() in text.lower():
        score += 1.0
    # Slight diversity bonus for non-degenerate multi-word completions
    words = text.split()
    if len(words) >= 2:
        score += 0.2 * (len(set(words)) / len(words))
    return score


def run_grpo(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    prompts: list[GrpoPrompt] | None = None,
    reward_fn: Callable[[GrpoPrompt, str], float] | None = None,
    group_size: int = 4,
    max_new_tokens: int = 12,
    kl_coef: float = 0.04,
    clip_eps: float = 0.2,
    max_steps: int = 10,
    lr: float = 1e-4,
    lora: LoraConfig | None = None,
    device_pref: Literal["auto", "cuda", "mps", "cpu"] = "auto",
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto",
    activation_checkpointing: bool = False,
    stop_event: threading.Event | None = None,
) -> PostTrainResult:
    """Run Group Relative Policy Optimization (GRPO / RLVR) with verifiable rewards."""
    t0 = time.perf_counter()
    device = resolve_device(device_pref)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    eff_precision, amp_dtype, scaler = _resolve_amp(precision, device)

    ckpt_path = Path(checkpoint_dir)
    model, spec, model_py, tokenizer, tok_path = _load_base_checkpoint(ckpt_path, device)
    if activation_checkpointing and hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing(True)
    ref_model = copy.deepcopy(model).eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    data = prompts or SAMPLE_GRPO_PROMPTS
    scorer = reward_fn or _default_verifiable_reward

    lora_summary = inject_lora(model, lora) if lora is not None else None
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters found. Check LoRA target_modules.")
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    metrics: list[PostTrainStepMetric] = []
    try:
        for step in range(1, max_steps + 1):
            if stop_event is not None and stop_event.is_set():
                break
            item = data[(step - 1) % len(data)]
            p_ids = tokenizer.encode(item.prompt).ids or [0]

            # 1. Sample a group of G rollouts from current policy (no grad)
            model.eval()
            rollout_ids: list[list[int]] = []
            rewards: list[float] = []
            old_lps: list[torch.Tensor] = []
            ref_lps: list[torch.Tensor] = []

            with torch.no_grad():
                prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device)
                for _ in range(group_size):
                    gen_full = model.generate(
                        prompt_t, max_new_tokens=max_new_tokens, temperature=0.9, top_k=30
                    )
                    comp_ids = gen_full[0, len(p_ids) :].tolist()
                    old_lp = _sequence_completion_logprob(
                        model, p_ids, comp_ids, spec.max_seq_len, device, amp_dtype=amp_dtype
                    )
                    ref_lp = _sequence_completion_logprob(
                        ref_model, p_ids, comp_ids, spec.max_seq_len, device, amp_dtype=amp_dtype
                    )
                    if old_lp is None or ref_lp is None:
                        continue
                    comp_text = tokenizer.decode(comp_ids, skip_special_tokens=True)
                    rollout_ids.append(comp_ids)
                    rewards.append(float(scorer(item, comp_text)))
                    old_lps.append(old_lp)
                    ref_lps.append(ref_lp)

            if not rollout_ids:
                continue

            # 2. Group-relative normalized advantages
            r_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
            mean_r = r_tensor.mean()
            std_r = r_tensor.std(unbiased=False)
            advantages = (r_tensor - mean_r) / (std_r + 1e-6)

            # 3. Clipped policy gradient + KL penalty update (eval() keeps dropout matched)
            model.eval()
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.tensor(0.0, device=device)
            total_kl = 0.0
            n_rollouts = len(rollout_ids)

            for i, comp_ids in enumerate(rollout_ids):
                new_lp = _sequence_completion_logprob(
                    model, p_ids, comp_ids, spec.max_seq_len, device, amp_dtype=amp_dtype
                )
                if new_lp is None:
                    continue
                log_ratio = (new_lp - old_lps[i]).clamp(-10.0, 10.0)
                ratio = torch.exp(log_ratio)
                adv = advantages[i]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                # Schulman unbiased KL estimator: exp(ref - pi) - (ref - pi) - 1
                ref_diff = (ref_lps[i] - new_lp).clamp(-10.0, 10.0)
                kl = torch.exp(ref_diff) - ref_diff - 1.0
                total_loss = (
                    total_loss + (-torch.minimum(surr1, surr2) + kl_coef * kl) / n_rollouts
                )
                total_kl += float(kl.item()) / n_rollouts

            loss_val = float(total_loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(
                    f"GRPO diverged at step {step}: non-finite loss ({loss_val}). "
                    "Try lowering learning rate."
                )
            if scaler is not None:
                scaler.scale(total_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()

            metrics.append(
                PostTrainStepMetric(
                    step=step,
                    loss=round(loss_val, 5),
                    aux_metric=round(float(mean_r.item()), 4),
                    kl_div=round(total_kl, 5),
                )
            )

        final_loss = metrics[-1].loss if metrics else 0.0
        final_reward = metrics[-1].aux_metric if metrics else 0.0
        saved_ckpt, adapter_dir = _save_posttrained_checkpoint(
            Path(output_dir),
            model,
            spec,
            model_py,
            tok_path,
            lora,
            "grpo",
            len(metrics),
            final_loss,
            src_ckpt_dir=ckpt_path,
        )
    finally:
        del optimizer, ref_model, model
        release_device_memory()
    return PostTrainResult(
        method="grpo",
        checkpoint_dir=str(saved_ckpt.resolve()),
        adapter_dir=str(adapter_dir.resolve()) if adapter_dir else None,
        device=str(device),
        precision=eff_precision,
        steps_completed=len(metrics),
        initial_loss=metrics[0].loss if metrics else 0.0,
        final_loss=final_loss,
        final_aux_metric=final_reward,
        lora=lora_summary,
        elapsed_sec=round(time.perf_counter() - t0, 2),
        metrics=metrics,
    )
