"""From-scratch PyTorch pretraining runner (CUDA / Apple MPS / CPU).

Instantiates the exact `MoldLLM` produced by `mold_core.codegen` so there is
zero architectural drift between static analysis, generated code, and training.
"""

from __future__ import annotations

import gc
import json
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
from pydantic import BaseModel, Field
from safetensors.torch import load_model, save_model
from tokenizers import Tokenizer

from mold_core.codegen import generate_pytorch_project
from mold_core.ir import ArchitectureSpec
from mold_runtime.data import MemmapTokenDataset, load_shard_manifest
from mold_runtime.tokenizer import load_tokenizer


class PretrainRunConfig(BaseModel):
    run_name: str = "pretrain"
    output_dir: str = "./runs/default"
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    max_steps: int = Field(default=60, ge=1)
    seq_len: int = Field(default=128, ge=4)
    micro_batch_size: int = Field(default=4, ge=1)
    grad_accum_steps: int = Field(default=1, ge=1)
    lr: float = Field(default=3e-4, gt=0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    weight_decay: float = Field(default=0.1, ge=0.0)
    warmup_steps: int = Field(default=10, ge=0)
    decay_ratio: float = Field(default=0.2, gt=0.0, lt=1.0)
    lr_schedule: Literal["cosine", "wsd", "constant"] = "wsd"
    max_grad_norm: float = Field(default=1.0, gt=0)
    eval_interval: int = Field(default=20, ge=1)
    eval_batches: int = Field(default=4, ge=1)
    checkpoint_interval: int = Field(default=50, ge=1)
    sample_prompt: str = "Transformers "
    sample_tokens: int = Field(default=24, ge=0)
    seed: int = 42


class TrainStepEvent(BaseModel):
    step: int
    max_steps: int
    train_loss: float
    val_loss: float | None = None
    lr: float
    grad_norm: float
    tokens_seen: int
    tokens_per_sec: float
    elapsed_sec: float
    sample_text: str | None = None


class TrainRunResult(BaseModel):
    run_name: str
    run_dir: str
    checkpoint_dir: str
    device: str
    precision: str
    total_params: int
    steps_completed: int
    final_train_loss: float
    final_val_loss: float | None = None
    tokens_seen: int
    elapsed_sec: float
    stopped_early: bool = False
    metrics: list[TrainStepEvent] = Field(default_factory=list)


def release_device_memory() -> None:
    """Reclaim Python objects and release cached CUDA/Apple MPS memory pools."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        mps_mod = getattr(torch, "mps", None)
        if mps_mod is not None and hasattr(mps_mod, "empty_cache"):
            mps_mod.empty_cache()


def resolve_device(requested: Literal["auto", "cuda", "mps", "cpu"]) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Requested CUDA device is not available on this host. "
                "Use device='auto' or 'cpu'."
            )
        return torch.device("cuda")
    if requested == "mps":
        if getattr(torch.backends, "mps", None) is None or not torch.backends.mps.is_available():
            raise RuntimeError(
                "Requested Apple MPS device is not available on this host. "
                "Use device='auto' or 'cpu'."
            )
        return torch.device("mps")
    if requested == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_precision(
    requested: Literal["auto", "bf16", "fp16", "fp32"],
    device: torch.device,
) -> Literal["bf16", "fp16", "fp32"]:
    if requested == "auto":
        if device.type == "cuda":
            return "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        # FP32 on MPS/CPU guarantees deterministic, NaN-free local prototyping on small models
        return "fp32"
    if requested == "fp16" and device.type != "cuda":
        # FP16 autocast + GradScaler is CUDA-only; report actual fp32 cleanly instead of lying
        return "fp32"
    if requested == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        # Pre-Ampere CUDA GPUs (T4/V100/RTX 20xx) lack native BF16; fall back cleanly to FP16
        return "fp16"
    if requested == "bf16" and device.type == "mps":
        try:
            with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                _ = torch.zeros(1, device="mps") + 1.0
        except (RuntimeError, TypeError):
            return "fp32"
    return requested


def compute_lr(
    step: int,
    max_steps: int,
    base_lr: float,
    min_lr_ratio: float,
    warmup_steps: int,
    schedule: Literal["cosine", "wsd", "constant"],
    decay_ratio: float = 0.2,
) -> float:
    """Compute step learning rate for Warmup + (Constant | Cosine | WSD) schedule."""
    min_lr = base_lr * min_lr_ratio
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * (step / warmup_steps)
    if schedule == "constant" or max_steps <= warmup_steps:
        return base_lr

    if schedule == "cosine":
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + coeff * (base_lr - min_lr)

    # WSD: Warmup -> Stable -> Linear/Cosine Decay over final `decay_ratio` steps
    decay_steps = max(1, int((max_steps - warmup_steps) * decay_ratio))
    decay_start = max_steps - decay_steps
    if step <= decay_start:
        return base_lr
    progress = (step - decay_start) / max(1, decay_steps)
    progress = min(1.0, max(0.0, progress))
    return base_lr - progress * (base_lr - min_lr)


def instantiate_model_from_spec(spec: ArchitectureSpec) -> tuple[nn.Module, str]:
    """Generate and instantiate `MoldLLM` directly from `ArchitectureSpec`."""
    generated = generate_pytorch_project(spec)
    namespace: dict[str, Any] = {}
    exec(compile(generated.model_py, f"<mold:{spec.name}>", "exec"), namespace)
    model: nn.Module = namespace["MoldLLM"](namespace["MODEL_CONFIG"])
    return model, generated.model_py


def _build_adamw(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    seen: set[int] = set()
    for param in model.parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def save_checkpoint(
    checkpoint_dir: Path,
    model: nn.Module,
    spec: ArchitectureSpec,
    model_py: str,
    tokenizer_path: Path,
    optimizer: torch.optim.Optimizer,
    step: int,
    tokens_seen: int,
    last_loss: float,
) -> Path:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_model(model, str(checkpoint_dir / "model.safetensors"))
    spec.save_json(checkpoint_dir / "config.json")
    (checkpoint_dir / "model.py").write_text(model_py, encoding="utf-8")
    (checkpoint_dir / "tokenizer.json").write_bytes(tokenizer_path.read_bytes())
    torch.save(optimizer.state_dict(), checkpoint_dir / "optimizer.pt")
    state = {
        "step": step,
        "tokens_seen": tokens_seen,
        "last_loss": last_loss,
        "architecture_name": spec.name,
    }
    (checkpoint_dir / "train_state.json").write_text(
        json.dumps(state, indent=2) + "\n", encoding="utf-8"
    )
    return checkpoint_dir


def _sample_batch(
    dataset: MemmapTokenDataset,
    batch_size: int,
    generator: torch.Generator,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.randint(0, len(dataset), (batch_size,), generator=generator).tolist()
    xs: list[torch.Tensor] = []
    ys: list[torch.Tensor] = []
    for i in indices:
        x, y = dataset[i]
        xs.append(x)
        ys.append(y)
    return torch.stack(xs).to(device), torch.stack(ys).to(device)


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    val_ds: MemmapTokenDataset,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> float:
    model.eval()
    eval_gen = torch.Generator().manual_seed(1337)
    losses: list[float] = []
    for _ in range(eval_batches):
        x, y = _sample_batch(val_ds, batch_size, eval_gen, device)
        if amp_dtype is not None:
            with torch.autocast(device_type=device.type, dtype=amp_dtype):
                _, loss = model(x, targets=y)
        else:
            _, loss = model(x, targets=y)
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / max(1, len(losses))


@torch.no_grad()
def _generate_sample(
    model: nn.Module,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int,
    device: torch.device,
) -> str:
    if max_new_tokens <= 0:
        return ""
    model.eval()
    enc = tokenizer.encode(prompt)
    ids = enc.ids or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(idx, max_new_tokens=max_new_tokens, temperature=0.8, top_k=20)
    text = tokenizer.decode(out[0].tolist(), skip_special_tokens=True)
    model.train()
    return text


def run_pretrain(
    spec: ArchitectureSpec,
    shard_dir: str | Path,
    tokenizer_path_or_dir: str | Path,
    config: PretrainRunConfig,
    resume_from: str | Path | None = None,
    on_step: Callable[[TrainStepEvent], None] | None = None,
    stop_event: threading.Event | None = None,
) -> TrainRunResult:
    """Execute a complete from-scratch pretraining run on CUDA, Apple MPS, or CPU."""
    torch.manual_seed(config.seed)
    device = resolve_device(config.device)
    precision = resolve_precision(config.precision, device)

    tok_path = Path(tokenizer_path_or_dir)
    if tok_path.is_dir():
        tok_path = tok_path / "tokenizer.json"
    tokenizer = load_tokenizer(tok_path)

    manifest = load_shard_manifest(shard_dir)
    if manifest.vocab_size > spec.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({manifest.vocab_size}) exceeds "
            f"ArchitectureSpec vocab_size ({spec.vocab_size})."
        )

    eff_seq_len = min(config.seq_len, spec.max_seq_len, manifest.val_tokens - 1)
    if eff_seq_len < 4:
        raise ValueError(
            f"Validation shard too small ({manifest.val_tokens} tok) for seq_len={config.seq_len}."
        )

    train_ds = MemmapTokenDataset(manifest.train_path, manifest.dtype, eff_seq_len)
    val_ds = MemmapTokenDataset(manifest.val_path, manifest.dtype, eff_seq_len)

    model, model_py = instantiate_model_from_spec(spec)
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    optimizer = _build_adamw(model, config.lr, config.weight_decay)

    start_step = 0
    tokens_seen = 0
    resumed_last_loss = 0.0
    if resume_from is not None:
        resume_dir = Path(resume_from)
        resume_weights = resume_dir / "model.safetensors"
        if not resume_weights.is_file():
            raise FileNotFoundError(f"Resume checkpoint weights not found: {resume_weights}")
        load_model(model, str(resume_weights))
        opt_path = resume_dir / "optimizer.pt"
        if opt_path.is_file():
            optimizer.load_state_dict(torch.load(opt_path, map_location=device, weights_only=True))
        state_path = resume_dir / "train_state.json"
        if state_path.is_file():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            start_step = int(state.get("step", 0))
            tokens_seen = int(state.get("tokens_seen", 0))
            resumed_last_loss = float(state.get("last_loss", 0.0))

    run_dir = Path(config.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = run_dir / "metrics.jsonl"
    spec.save_json(run_dir / "arch.json")
    (run_dir / "run_config.json").write_text(
        config.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    amp_dtype: torch.dtype | None = None
    if precision == "bf16" and device.type in ("cuda", "cpu", "mps"):
        amp_dtype = torch.bfloat16
    elif precision == "fp16" and device.type == "cuda":
        amp_dtype = torch.float16
    use_scaler = precision == "fp16" and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    rng = torch.Generator().manual_seed(config.seed + start_step)
    t_start = time.perf_counter()
    events: list[TrainStepEvent] = []
    last_train_loss = resumed_last_loss
    last_val_loss: float | None = None
    stopped_early = False
    completed_step = start_step

    model.train()
    tokens_per_step = config.micro_batch_size * eff_seq_len * config.grad_accum_steps

    for step in range(start_step + 1, config.max_steps + 1):
        if stop_event is not None and stop_event.is_set():
            stopped_early = True
            break

        step_t0 = time.perf_counter()
        lr = compute_lr(
            step=step,
            max_steps=config.max_steps,
            base_lr=config.lr,
            min_lr_ratio=config.min_lr_ratio,
            warmup_steps=config.warmup_steps,
            schedule=config.lr_schedule,
            decay_ratio=config.decay_ratio,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(config.grad_accum_steps):
            x, y = _sample_batch(train_ds, config.micro_batch_size, rng, device)
            if amp_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    _, loss = model(x, targets=y)
            else:
                _, loss = model(x, targets=y)

            scaled_loss = loss / config.grad_accum_steps
            if scaler is not None:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            accum_loss += float(loss.item()) / config.grad_accum_steps

        if scaler is not None:
            scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm))
        if not math.isfinite(accum_loss) or not math.isfinite(grad_norm):
            raise RuntimeError(
                f"Training diverged at step {step}: loss={accum_loss}, grad_norm={grad_norm}. "
                "Try lowering learning rate or switching precision to fp32."
            )
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        tokens_seen += tokens_per_step
        step_dt = max(1e-6, time.perf_counter() - step_t0)
        elapsed = time.perf_counter() - t_start
        last_train_loss = accum_loss
        completed_step = step

        val_loss: float | None = None
        sample_text: str | None = None
        if step == 1 or step % config.eval_interval == 0 or step == config.max_steps:
            val_loss = _evaluate(
                model, val_ds, config.micro_batch_size, config.eval_batches, device, amp_dtype
            )
            last_val_loss = val_loss
            if config.sample_tokens > 0:
                sample_text = _generate_sample(
                    model, tokenizer, config.sample_prompt, config.sample_tokens, device
                )

        event = TrainStepEvent(
            step=step,
            max_steps=config.max_steps,
            train_loss=round(accum_loss, 5),
            val_loss=round(val_loss, 5) if val_loss is not None else None,
            lr=lr,
            grad_norm=round(grad_norm, 4),
            tokens_seen=tokens_seen,
            tokens_per_sec=round(tokens_per_step / step_dt, 1),
            elapsed_sec=round(elapsed, 2),
            sample_text=sample_text,
        )
        events.append(event)
        with metrics_file.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")

        if on_step is not None:
            on_step(event)

        if step % config.checkpoint_interval == 0 and step < config.max_steps:
            save_checkpoint(
                run_dir / f"checkpoint-{step}",
                model,
                spec,
                model_py,
                tok_path,
                optimizer,
                step,
                tokens_seen,
                last_train_loss,
            )

    final_ckpt = save_checkpoint(
        run_dir / "checkpoint-final",
        model,
        spec,
        model_py,
        tok_path,
        optimizer,
        completed_step,
        tokens_seen,
        last_train_loss,
    )

    result = TrainRunResult(
        run_name=config.run_name,
        run_dir=str(run_dir.resolve()),
        checkpoint_dir=str(final_ckpt.resolve()),
        device=str(device),
        precision=precision,
        total_params=total_params,
        steps_completed=completed_step,
        final_train_loss=round(last_train_loss, 5),
        final_val_loss=round(last_val_loss, 5) if last_val_loss is not None else None,
        tokens_seen=tokens_seen,
        elapsed_sec=round(time.perf_counter() - t_start, 2),
        stopped_early=stopped_early,
        metrics=events,
    )
    (run_dir / "result.json").write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return result
