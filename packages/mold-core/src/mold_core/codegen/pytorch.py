"""Pure-Python generator emitting standalone, hackable PyTorch `model.py` + `config.json`.

Design contract:
- Emitted `model.py` depends ONLY on `torch` and Python stdlib (zero dependency on `mold-core`).
- Emits only the architectural components actually used by the given `ArchitectureSpec`.
- Parameter layout matches `mold_core.analyzer.metrics.compute_parameters` with 0% error.
"""

from __future__ import annotations

import pprint
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from mold_core.analyzer.linter import lint_architecture
from mold_core.analyzer.metrics import compute_parameters
from mold_core.ir.architecture import (
    ArchitectureSpec,
    AttentionMixer,
    DenseFfn,
    MlaMixer,
    MoEFfn,
    SsmMixer,
)


class GeneratedFiles(BaseModel):
    config_json: str
    model_py: str
    verify_py: str

    def write(self, out_dir: str | Path) -> list[Path]:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        paths = [
            target / "config.json",
            target / "model.py",
            target / "verify.py",
        ]
        paths[0].write_text(self.config_json, encoding="utf-8")
        paths[1].write_text(self.model_py, encoding="utf-8")
        paths[2].write_text(self.verify_py, encoding="utf-8")
        return paths


def _serialize_layer_configs(spec: ArchitectureSpec) -> list[dict[str, Any]]:
    """Flatten Macro Stages into an ordered per-layer config list for clean codegen."""
    layers: list[dict[str, Any]] = []
    for _, _, block in spec.iter_blocks():
        mixer_cfg: dict[str, Any]
        if isinstance(block.mixer, AttentionMixer):
            mixer_cfg = {
                "type": "attention",
                "n_heads": block.mixer.n_heads,
                "n_kv_heads": block.mixer.n_kv_heads,
                "head_dim": block.mixer.resolved_head_dim(spec.d_model),
                "bias": block.mixer.bias,
                "qk_norm": block.mixer.qk_norm,
                "sliding_window": block.mixer.sliding_window,
                "dropout": block.mixer.dropout,
            }
        elif isinstance(block.mixer, MlaMixer):
            mixer_cfg = {
                "type": "mla",
                "n_heads": block.mixer.n_heads,
                "kv_lora_rank": block.mixer.kv_lora_rank,
                "q_lora_rank": block.mixer.q_lora_rank,
                "qk_nope_head_dim": block.mixer.qk_nope_head_dim,
                "qk_rope_head_dim": block.mixer.qk_rope_head_dim,
                "v_head_dim": block.mixer.v_head_dim,
                "bias": block.mixer.bias,
                "dropout": block.mixer.dropout,
            }
        else:
            mixer_cfg = {
                "type": "ssm",
                "d_inner": block.mixer.resolved_d_inner(spec.d_model),
                "d_state": block.mixer.d_state,
                "d_conv": block.mixer.d_conv,
                "dt_rank": block.mixer.resolved_dt_rank(spec.d_model),
                "bias": block.mixer.bias,
            }

        ffn_cfg: dict[str, Any]
        if isinstance(block.ffn, DenseFfn):
            ffn_cfg = {
                "type": "dense",
                "activation": block.ffn.activation,
                "intermediate_size": block.ffn.intermediate_size,
                "bias": block.ffn.bias,
            }
        else:
            ffn_cfg = {
                "type": "moe",
                "activation": block.ffn.activation,
                "intermediate_size": block.ffn.intermediate_size,
                "num_experts": block.ffn.num_experts,
                "top_k": block.ffn.top_k,
                "num_shared_experts": block.ffn.num_shared_experts,
                "shared_intermediate_size": block.ffn.resolved_shared_intermediate(),
                "router_aux_loss_coef": block.ffn.router_aux_loss_coef,
                "bias": block.ffn.bias,
            }

        layers.append(
            {
                "norm_position": block.norm_position,
                "norm": block.norm.model_dump(),
                "mixer": mixer_cfg,
                "ffn": ffn_cfg,
            }
        )
    return layers


def _render_model_py(spec: ArchitectureSpec) -> str:
    layers = _serialize_layer_configs(spec)
    uses_attn = any(isinstance(b.mixer, AttentionMixer) for _, _, b in spec.iter_blocks())
    uses_mla = any(isinstance(b.mixer, MlaMixer) for _, _, b in spec.iter_blocks())
    uses_ssm = any(isinstance(b.mixer, SsmMixer) for _, _, b in spec.iter_blocks())
    uses_rms = (
        uses_mla
        or spec.final_norm.type == "rms_norm"
        or any(
            b.norm.type == "rms_norm"
            or (isinstance(b.mixer, AttentionMixer) and b.mixer.qk_norm)
            for _, _, b in spec.iter_blocks()
        )
    )
    uses_moe = any(isinstance(b.ffn, MoEFfn) for _, _, b in spec.iter_blocks())
    uses_rope = uses_mla or (uses_attn and spec.pos_encoding.type == "rope")
    uses_alibi = uses_attn and spec.pos_encoding.type == "alibi"

    sections: list[str] = []

    model_config_dict = {
        "name": spec.name,
        "vocab_size": spec.vocab_size,
        "max_seq_len": spec.max_seq_len,
        "d_model": spec.d_model,
        "tie_word_embeddings": spec.tie_word_embeddings,
        "embed_scale": spec.embed_scale,
        "emb_dropout": spec.emb_dropout,
        "pos_encoding": spec.pos_encoding.model_dump(),
        "final_norm": spec.final_norm.model_dump(),
        "init": spec.init.model_dump(),
        "layers": layers,
    }
    rendered_config = pprint.pformat(model_config_dict, sort_dicts=False, width=100)

    sections.append(
        f'''"""Auto-generated by Mold from ArchitectureSpec `{spec.name}`.

Standalone PyTorch implementation with zero dependency on `mold-core`.
Edit freely—this file is designed to be readable, hackable, and ejectable.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

MODEL_CONFIG: dict[str, Any] = {rendered_config}
'''
    )

    if uses_rms:
        sections.append(
            '''
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight
'''
        )

    sections.append(
        '''
def build_norm(cfg: dict[str, Any], dim: int) -> nn.Module:
    if cfg["type"] == "rms_norm":
        return RMSNorm(dim, eps=cfg["eps"])
    return nn.LayerNorm(dim, eps=cfg["eps"], bias=cfg["bias"])


def _activation_fn(name: str, x: torch.Tensor) -> torch.Tensor:
    if name in ("swiglu", "silu"):
        return F.silu(x)
    if name in ("geglu_tanh", "gelu_tanh"):
        return F.gelu(x, approximate="tanh")
    if name in ("geglu", "gelu"):
        return F.gelu(x)
    if name == "relu":
        return F.relu(x)
    raise ValueError(f"Unsupported activation: {name}")
'''
    )

    if uses_rope:
        sections.append(
            '''
def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    theta: float = 10000.0,
    yarn_scale: float = 1.0,
    style: str = "interleaved",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embedding (`interleaved` or HF `neox` half-split) to (B, H, T, D)."""
    seq_len = q.size(-2)
    head_dim = q.size(-1)
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=q.device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(seq_len, device=q.device, dtype=torch.float32) / yarn_scale
    freqs = torch.outer(positions, inv_freq)
    cos = freqs.cos().to(q.dtype)[None, None, :, :]
    sin = freqs.sin().to(q.dtype)[None, None, :, :]

    if style == "neox":
        half = head_dim // 2

        def _rotate_neox(x: torch.Tensor) -> torch.Tensor:
            x1 = x[..., :half]
            x2 = x[..., half:]
            return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)

        return _rotate_neox(q), _rotate_neox(k)

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)

    return _rotate(q), _rotate(k)
'''
        )

    if uses_alibi:
        sections.append(
            '''
def build_alibi_bias(
    n_heads: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Compute Press et al. ALiBi causal additive bias (1, H, T, T)."""
    closest_pow2 = 2 ** math.floor(math.log2(n_heads))
    base = 2.0 ** (-(2.0 ** -(math.log2(closest_pow2) - 3)))
    powers = torch.arange(1, closest_pow2 + 1, device=device, dtype=torch.float32)
    slopes = base ** powers
    if closest_pow2 != n_heads:
        extra_base = 2.0 ** (-(2.0 ** -(math.log2(2 * closest_pow2) - 3)))
        extra_powers = torch.arange(
            1, 2 * (n_heads - closest_pow2) + 1, 2, device=device, dtype=torch.float32
        )
        slopes = torch.cat([slopes, extra_base ** extra_powers])
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    rel = pos[None, :] - pos[:, None]  # (T, T), <= 0 in lower triangle
    bias = slopes[:, None, None] * rel[None, :, :]
    causal = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=device), diagonal=1)
    return (bias + causal[None, :, :]).to(dtype).unsqueeze(0)
'''
        )

    if uses_attn:
        sections.append(
            '''
class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        cfg: dict[str, Any],
        pos_cfg: dict[str, Any],
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.n_heads: int = cfg["n_heads"]
        self.n_kv_heads: int = cfg["n_kv_heads"]
        self.head_dim: int = cfg["head_dim"]
        self.kv_repeat: int = self.n_heads // self.n_kv_heads
        self.sliding_window: int | None = cfg["sliding_window"]
        self.dropout: float = cfg["dropout"]
        self.pos_type: str = pos_cfg["type"]
        self.rope_theta: float = pos_cfg["rope_theta"]
        self.yarn_scale: float = pos_cfg["yarn_scale"]
        self.rope_style: str = pos_cfg.get("rope_style", "interleaved")

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        bias = cfg["bias"]

        self.q_proj = nn.Linear(d_model, q_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, kv_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=bias)
        self.o_proj = nn.Linear(q_dim, d_model, bias=bias)

        self.qk_norm: bool = cfg["qk_norm"]
        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if self.pos_type == "rope":
            q, k = apply_rope(
                q, k, theta=self.rope_theta, yarn_scale=self.yarn_scale, style=self.rope_style
            )

        if self.kv_repeat > 1:
            k = k.repeat_interleave(self.kv_repeat, dim=1)
            v = v.repeat_interleave(self.kv_repeat, dim=1)

        drop_p = self.dropout if self.training else 0.0
        attn_mask: torch.Tensor | None = None
        is_causal = True

        if self.pos_type == "alibi":
            attn_mask = build_alibi_bias(self.n_heads, seq_len, x.device, x.dtype)
            is_causal = False

        if self.sliding_window is not None and self.sliding_window < seq_len:
            idx = torch.arange(seq_len, device=x.device)
            dist = idx[:, None] - idx[None, :]
            allowed = (dist >= 0) & (dist < self.sliding_window)
            sw_mask = torch.where(allowed, 0.0, float("-inf")).to(x.dtype)
            attn_mask = sw_mask if attn_mask is None else attn_mask + sw_mask
            is_causal = False

        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop_p, is_causal=is_causal
        )
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(y)
'''
        )

    if uses_mla:
        sections.append(
            '''
class MultiHeadLatentAttention(nn.Module):
    """DeepSeek-V2/V3 Multi-Head Latent Attention with compressed KV latent & decoupled RoPE."""

    def __init__(
        self,
        d_model: int,
        cfg: dict[str, Any],
        pos_cfg: dict[str, Any],
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.n_heads: int = cfg["n_heads"]
        self.kv_lora_rank: int = cfg["kv_lora_rank"]
        self.q_lora_rank: int | None = cfg["q_lora_rank"]
        self.qk_nope_head_dim: int = cfg["qk_nope_head_dim"]
        self.qk_rope_head_dim: int = cfg["qk_rope_head_dim"]
        self.qk_head_dim: int = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim: int = cfg["v_head_dim"]
        self.dropout: float = cfg["dropout"]
        self.rope_theta: float = pos_cfg["rope_theta"]
        self.yarn_scale: float = pos_cfg["yarn_scale"]
        self.rope_style: str = pos_cfg.get("rope_style", "interleaved")
        bias = cfg["bias"]

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(d_model, self.n_heads * self.qk_head_dim, bias=bias)
        else:
            self.q_a_proj = nn.Linear(d_model, self.q_lora_rank, bias=bias)
            self.q_a_norm = RMSNorm(self.q_lora_rank, eps=norm_eps)
            self.q_b_proj = nn.Linear(self.q_lora_rank, self.n_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(
            d_model, self.kv_lora_rank + self.qk_rope_head_dim, bias=bias
        )
        self.kv_a_norm = RMSNorm(self.kv_lora_rank, eps=norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.n_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(self.n_heads * self.v_head_dim, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        if self.q_lora_rank is None:
            q = self.q_proj(x)
        else:
            q = self.q_b_proj(self.q_a_norm(self.q_a_proj(x)))
        q = q.view(bsz, seq_len, self.n_heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(x)
        c_kv, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        kv = self.kv_b_proj(self.kv_a_norm(c_kv))
        kv = kv.view(bsz, seq_len, self.n_heads, self.qk_nope_head_dim + self.v_head_dim)
        kv = kv.transpose(1, 2)
        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        k_pe = k_pe.view(bsz, seq_len, 1, self.qk_rope_head_dim).transpose(1, 2)
        q_pe, k_pe = apply_rope(
            q_pe, k_pe, theta=self.rope_theta, yarn_scale=self.yarn_scale, style=self.rope_style
        )

        q_full = torch.cat([q_nope, q_pe], dim=-1)
        k_full = torch.cat([k_nope, k_pe.expand(-1, self.n_heads, -1, -1)], dim=-1)

        drop_p = self.dropout if self.training else 0.0
        if self.qk_head_dim == self.v_head_dim:
            y = F.scaled_dot_product_attention(q_full, k_full, v, dropout_p=drop_p, is_causal=True)
        else:
            # Manual causal attention when qk_head_dim != v_head_dim (avoids Flash/SDPA mismatch)
            scale = self.qk_head_dim**-0.5
            scores = torch.matmul(q_full, k_full.transpose(-2, -1)) * scale
            causal = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=scores.dtype),
                diagonal=1,
            )
            attn = F.softmax(scores + causal, dim=-1, dtype=torch.float32).to(x.dtype)
            if drop_p > 0.0:
                attn = F.dropout(attn, p=drop_p, training=True)
            y = torch.matmul(attn, v)
        y = y.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.v_head_dim)
        return self.o_proj(y)
'''
        )

    if uses_ssm:
        sections.append(
            '''
class SelectiveSSM(nn.Module):
    """Pure-PyTorch Selective State Space (Mamba-1 style) sequence mixer."""

    def __init__(self, d_model: int, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.d_inner: int = cfg["d_inner"]
        self.d_state: int = cfg["d_state"]
        self.d_conv: int = cfg["d_conv"]
        self.dt_rank: int = cfg["dt_rank"]
        bias = cfg["bias"]

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=bias)
        self.conv1d = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=self.d_conv,
            groups=self.d_inner,
            padding=self.d_conv - 1,
            bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        a_init = torch.arange(1, self.d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(a_init))
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        xz = self.in_proj(x)
        u, z = xz.chunk(2, dim=-1)

        u = self.conv1d(u.transpose(1, 2))[..., :seq_len].transpose(1, 2)
        u = F.silu(u)

        x_dbl = self.x_proj(u)
        dt, b_mat, c_mat = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))

        a_mat = -torch.exp(self.A_log.float())  # (D_inner, N)
        state = torch.zeros(bsz, self.d_inner, self.d_state, device=x.device, dtype=torch.float32)
        outputs: list[torch.Tensor] = []

        for t in range(seq_len):
            dt_t = dt[:, t, :].float().unsqueeze(-1)
            u_t = u[:, t, :].float().unsqueeze(-1)
            b_t = b_mat[:, t, :].float().unsqueeze(1)
            c_t = c_mat[:, t, :].float().unsqueeze(1)

            da = torch.exp(dt_t * a_mat.unsqueeze(0))
            db_u = dt_t * b_t * u_t
            state = da * state + db_u
            y_t = (state * c_t).sum(dim=-1) + self.D.float() * u[:, t, :].float()
            outputs.append(y_t.to(x.dtype))

        y = torch.stack(outputs, dim=1) * F.silu(z)
        return self.out_proj(y)
'''
        )

    sections.append(
        '''
class DenseMLP(nn.Module):
    def __init__(
        self, d_model: int, intermediate_size: int, activation: str, bias: bool
    ) -> None:
        super().__init__()
        self.activation = activation
        self.is_gated = activation in ("swiglu", "geglu", "geglu_tanh")
        if self.is_gated:
            self.gate_proj = nn.Linear(d_model, intermediate_size, bias=bias)
            self.up_proj = nn.Linear(d_model, intermediate_size, bias=bias)
            self.down_proj = nn.Linear(intermediate_size, d_model, bias=bias)
        else:
            self.up_proj = nn.Linear(d_model, intermediate_size, bias=bias)
            self.down_proj = nn.Linear(intermediate_size, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_gated:
            gated = _activation_fn(self.activation, self.gate_proj(x)) * self.up_proj(x)
            return self.down_proj(gated)
        return self.down_proj(_activation_fn(self.activation, self.up_proj(x)))
'''
    )

    if uses_moe:
        sections.append(
            '''
class MoEFeedForward(nn.Module):
    """Sparse Top-K Mixture-of-Experts with optional DeepSeek-style shared experts.

    Uses static-shape masked dispatch so forward passes are compatible with
    `torch.device("meta")`, `torch.compile`, MPS, and CUDA out of the box.
    """

    def __init__(self, d_model: int, cfg: dict[str, Any]) -> None:
        super().__init__()
        self.num_experts: int = cfg["num_experts"]
        self.top_k: int = cfg["top_k"]
        self.aux_loss_coef: float = cfg["router_aux_loss_coef"]

        self.router = nn.Linear(d_model, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                DenseMLP(d_model, cfg["intermediate_size"], cfg["activation"], cfg["bias"])
                for _ in range(self.num_experts)
            ]
        )
        self.shared_experts = nn.ModuleList(
            [
                DenseMLP(
                    d_model, cfg["shared_intermediate_size"], cfg["activation"], cfg["bias"]
                )
                for _ in range(cfg["num_shared_experts"])
            ]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        router_logits = self.router(x)
        probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)

        topk_vals, topk_idx = torch.topk(router_logits, self.top_k, dim=-1)
        topk_weights = F.softmax(topk_vals, dim=-1, dtype=torch.float32).to(x.dtype)

        gates = torch.zeros_like(router_logits)
        gates.scatter_(-1, topk_idx, topk_weights)

        out = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            out = out + gates[..., i : i + 1] * expert(x)

        for shared in self.shared_experts:
            out = out + shared(x)

        # Switch Transformer load-balancing auxiliary loss
        one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float().sum(dim=-2) / self.top_k
        f_i = one_hot.mean(dim=(0, 1))
        p_i = probs.mean(dim=(0, 1))
        aux_loss = self.aux_loss_coef * self.num_experts * (f_i * p_i).sum()
        return out, aux_loss
'''
        )

    sections.append(
        '''
class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, layer_cfg: dict[str, Any], pos_cfg: dict[str, Any]) -> None:
        super().__init__()
        self.norm_position: str = layer_cfg["norm_position"]
        self.norm1 = build_norm(layer_cfg["norm"], d_model)
        self.norm2 = build_norm(layer_cfg["norm"], d_model)

        norm_eps: float = float(layer_cfg["norm"]["eps"])
        mixer_cfg = layer_cfg["mixer"]
        if mixer_cfg["type"] == "attention":
            self.mixer: nn.Module = CausalSelfAttention(d_model, mixer_cfg, pos_cfg, norm_eps)
        elif mixer_cfg["type"] == "mla":
            self.mixer = MultiHeadLatentAttention(d_model, mixer_cfg, pos_cfg, norm_eps)
        else:
            self.mixer = SelectiveSSM(d_model, mixer_cfg)

        ffn_cfg = layer_cfg["ffn"]
        self.is_moe = ffn_cfg["type"] == "moe"
        if self.is_moe:
            self.ffn: nn.Module = MoEFeedForward(d_model, ffn_cfg)
        else:
            self.ffn = DenseMLP(
                d_model, ffn_cfg["intermediate_size"], ffn_cfg["activation"], ffn_cfg["bias"]
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        aux_loss: torch.Tensor | None = None
        if self.norm_position == "pre":
            x = x + self.mixer(self.norm1(x))
            h = self.norm2(x)
            if self.is_moe:
                ffn_out, aux_loss = self.ffn(h)
            else:
                ffn_out = self.ffn(h)
            x = x + ffn_out
        else:
            x = self.norm1(x + self.mixer(x))
            if self.is_moe:
                ffn_out, aux_loss = self.ffn(x)
            else:
                ffn_out = self.ffn(x)
            x = self.norm2(x + ffn_out)
        return x, aux_loss


class MoldLLM(nn.Module):
    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.config = config or MODEL_CONFIG
        d_model: int = self.config["d_model"]
        vocab_size: int = self.config["vocab_size"]
        max_seq_len: int = self.config["max_seq_len"]
        pos_cfg: dict[str, Any] = self.config["pos_encoding"]

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.embed_scale: float | None = self.config.get("embed_scale")
        self.pos_emb = (
            nn.Embedding(max_seq_len, d_model) if pos_cfg["type"] == "learned_abs" else None
        )
        self.emb_drop = nn.Dropout(self.config["emb_dropout"])
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, layer_cfg, pos_cfg) for layer_cfg in self.config["layers"]]
        )
        self.final_norm = build_norm(self.config["final_norm"], d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        if self.config["tie_word_embeddings"]:
            self.lm_head.weight = self.tok_emb.weight

        self.gradient_checkpointing: bool = False
        self._init_weights()

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Toggle per-block activation checkpointing to cut training VRAM ~60-75%."""
        self.gradient_checkpointing = bool(enabled)

    def _init_weights(self) -> None:
        std: float = self.config["init"]["std"]
        residual_scaling: str = self.config["init"]["residual_scaling"]
        n_layers = max(1, len(self.blocks))
        resid_std = (
            std / math.sqrt(2.0 * n_layers) if residual_scaling in ("gpt2", "mup") else std
        )

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                is_resid = name.endswith(("o_proj", "out_proj", "down_proj"))
                nn.init.normal_(module.weight, mean=0.0, std=resid_std if is_resid else std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len = input_ids.shape
        x = self.tok_emb(input_ids)
        if self.embed_scale is not None:
            x = x * self.embed_scale
        if self.pos_emb is not None:
            positions = torch.arange(seq_len, device=input_ids.device)
            x = x + self.pos_emb(positions)[None, :, :]
        x = self.emb_drop(x)

        total_aux: torch.Tensor | None = None
        for block in self.blocks:
            if self.gradient_checkpointing and self.training:
                x, aux = grad_checkpoint(block, x, use_reentrant=False)
            else:
                x, aux = block(x)
            if aux is not None:
                total_aux = aux if total_aux is None else total_aux + aux

        logits = self.lm_head(self.final_norm(x))

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            if total_aux is not None and self.training:
                loss = loss + total_aux
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        max_seq_len: int = self.config["max_seq_len"]
        for _ in range(max_new_tokens):
            idx_cond = input_ids[:, -max_seq_len:]
            logits, _ = self(idx_cond)
            next_logits = logits[:, -1, :].float()
            if temperature <= 1e-6:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, next_logits.size(-1))
                    v, _ = torch.topk(next_logits, k)
                    next_logits[next_logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat((input_ids, next_token), dim=1)
        return input_ids
'''
    )

    return "".join(sections).lstrip()


def _render_verify_py(spec: ArchitectureSpec, expected_params: int) -> str:
    return f'''"""Zero-memory meta-device verification script generated by Mold."""

from __future__ import annotations

import torch

from model import MODEL_CONFIG, MoldLLM


def main() -> None:
    expected_params = {expected_params}
    with torch.device("meta"):
        model = MoldLLM(MODEL_CONFIG)
        actual_params = sum(p.numel() for p in model.parameters())
        assert actual_params == expected_params, (
            f"Parameter mismatch! expected={{expected_params:,}}, actual={{actual_params:,}}"
        )
        dummy_ids = torch.zeros((2, min(16, MODEL_CONFIG["max_seq_len"])), dtype=torch.long)
        logits, loss = model(dummy_ids, targets=dummy_ids)
        assert logits.shape == (2, dummy_ids.size(1), MODEL_CONFIG["vocab_size"])
        assert loss is not None and loss.shape == ()

    print(
        f"[OK] {{MODEL_CONFIG['name']}}: {{actual_params:,}} params verified on meta device, "
        f"logits shape={{tuple(logits.shape)}}"
    )


if __name__ == "__main__":
    main()
'''


def generate_pytorch_project(spec: ArchitectureSpec) -> GeneratedFiles:
    """Validate an ArchitectureSpec and generate standalone PyTorch code."""
    diagnostics = lint_architecture(spec)
    errors = [d for d in diagnostics if d.severity == "error"]
    if errors:
        detail = "; ".join(f"[{e.code}] {e.location}: {e.message}" for e in errors)
        raise ValueError(f"Cannot generate PyTorch code for invalid architecture: {detail}")

    params = compute_parameters(spec)
    return GeneratedFiles(
        config_json=spec.to_json(indent=2) + "\n",
        model_py=_render_model_py(spec),
        verify_py=_render_verify_py(spec, params.total_params),
    )
