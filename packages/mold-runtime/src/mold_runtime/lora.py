"""Zero-dependency native PyTorch LoRA injector, adapter saver, and exact weight merger."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
from pydantic import BaseModel, Field
from safetensors.torch import load_file, save_file


class LoraConfig(BaseModel):
    rank: int = Field(default=8, ge=1)
    alpha: float = Field(default=16.0, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "kv_b_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )


class LoraSummary(BaseModel):
    total_params: int
    trainable_params: int
    trainable_pct: float
    adapted_modules: int
    rank: int
    alpha: float


class LoRALinear(nn.Module):
    """Drop-in `nn.Linear` wrapper adding low-rank adaptation `W + (alpha / r) * (B @ A)`."""

    def __init__(
        self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        for p in self.base.parameters():
            p.requires_grad = False

        device = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty((rank, base.in_features), device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base.out_features, rank), device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = (self.drop(x) @ self.lora_A.T) @ self.lora_B.T
        return base_out + self.scaling * delta

    @torch.no_grad()
    def merged_linear(self, *, requires_grad: bool | None = None) -> nn.Linear:
        """Fold `(alpha / r) * B @ A` into a plain `nn.Linear` with zero inference overhead.

        By default preserves `self.base.weight.requires_grad` so merging does not silently
        flip frozen base layers back to trainable.
        """
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        merged.weight.copy_(self.base.weight + delta_w)
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        target_grad = self.base.weight.requires_grad if requires_grad is None else requires_grad
        merged.weight.requires_grad_(target_grad)
        if merged.bias is not None:
            merged.bias.requires_grad_(target_grad)
        return merged


def inject_lora(model: nn.Module, config: LoraConfig) -> LoraSummary:
    """Freeze base parameters and wrap matching `nn.Linear` modules with `LoRALinear`."""
    for p in model.parameters():
        p.requires_grad = False

    targets = set(config.target_modules)
    adapted = 0

    def _replace(parent: nn.Module) -> None:
        nonlocal adapted
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and name in targets:
                setattr(
                    parent,
                    name,
                    LoRALinear(child, rank=config.rank, alpha=config.alpha, dropout=config.dropout),
                )
                adapted += 1
            else:
                _replace(child)

    _replace(model)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return LoraSummary(
        total_params=total,
        trainable_params=trainable,
        trainable_pct=round((trainable / max(1, total)) * 100.0, 3),
        adapted_modules=adapted,
        rank=config.rank,
        alpha=config.alpha,
    )


def merge_lora(model: nn.Module, *, freeze: bool | None = None) -> int:
    """Fold every `LoRALinear` back into plain `nn.Linear`; returns number merged.

    `freeze=None` preserves each base layer's original `requires_grad`; `freeze=True`
    forces merged layers frozen; `freeze=False` marks merged layers trainable.
    """
    merged_count = 0
    req_grad = None if freeze is None else (not freeze)

    def _fold(parent: nn.Module) -> None:
        nonlocal merged_count
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, name, child.merged_linear(requires_grad=req_grad))
                merged_count += 1
            else:
                _fold(child)

    _fold(model)
    return merged_count


def save_lora_adapter(model: nn.Module, config: LoraConfig, output_dir: str | Path) -> Path:
    """Save only LoRA adapter delta tensors (`adapter.safetensors` + `adapter_config.json`)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tensors = {
        name: param.detach().cpu().contiguous()
        for name, param in model.named_parameters()
        if "lora_A" in name or "lora_B" in name
    }
    save_file(tensors, str(out / "adapter.safetensors"))
    (out / "adapter_config.json").write_text(
        json.dumps(config.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    return out


def load_lora_adapter(
    model: nn.Module,
    adapter_dir: str | Path,
    *,
    merge: bool = False,
    freeze: bool | None = None,
) -> LoraSummary:
    """Inject and restore a saved LoRA adapter (`adapter_config.json` + `adapter.safetensors`)."""
    src = Path(adapter_dir)
    cfg_path = src / "adapter_config.json"
    weights_path = src / "adapter.safetensors"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"LoRA adapter config not found: {cfg_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"LoRA adapter weights not found: {weights_path}")

    config = LoraConfig.model_validate(json.loads(cfg_path.read_text(encoding="utf-8")))
    summary = inject_lora(model, config)

    saved_tensors = load_file(str(weights_path), device="cpu")
    param_map = dict(model.named_parameters())
    expected_keys = {k for k in param_map if "lora_A" in k or "lora_B" in k}
    missing = sorted(expected_keys - set(saved_tensors.keys()))
    unexpected = sorted(set(saved_tensors.keys()) - expected_keys)
    if missing or unexpected:
        raise ValueError(
            f"LoRA adapter mismatch with base model: missing={missing}, unexpected={unexpected}"
        )

    with torch.no_grad():
        for name, tensor in saved_tensors.items():
            param = param_map[name]
            param.copy_(tensor.to(device=param.device, dtype=param.dtype))

    if merge:
        merge_lora(model, freeze=freeze)
    return summary
