"""Native Apple Silicon MLX training backend (`backend: mlx_local`).

Builds an `mlx.nn.Module` directly from `ArchitectureSpec` supporting Attention (MHA/GQA/MQA,
QK-Norm, RoPE, ALiBi, Sliding Window), DeepSeek MLA, Selective SSM, Dense FFN, and Sparse MoE,
and saves checkpoints in PyTorch-compatible `model.safetensors` layout so MLX-trained models
work seamlessly with Mold Playground, GGUF export, and PyTorch loading.
"""

from __future__ import annotations

import importlib.util
import json
import math
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.numpy import save_file as save_safetensors_np

from mold_core.codegen import generate_pytorch_project
from mold_core.ir import (
    ArchitectureSpec,
    AttentionMixer,
    BlockSpec,
    DenseFfn,
    MlaMixer,
    MoEFfn,
    NormConfig,
    PosEncodingConfig,
    SsmMixer,
)
from mold_runtime.data import MemmapTokenDataset, load_shard_manifest
from mold_runtime.tokenizer import load_tokenizer
from mold_runtime.train import PretrainRunConfig, TrainRunResult, TrainStepEvent, compute_lr


def mlx_available() -> bool:
    """Return True if Apple MLX is importable on this host."""
    return importlib.util.find_spec("mlx") is not None


def _require_mlx() -> tuple[Any, Any, Any, Any]:
    if not mlx_available():
        raise RuntimeError(
            "Apple MLX is not installed on this platform. "
            "Use `backend='pytorch_local'` or install `mlx` on Apple Silicon macOS."
        )
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten

    return mx, nn, optim, tree_flatten


def build_mlx_model(spec: ArchitectureSpec, gradient_checkpointing: bool = False) -> Any:
    """Construct a native Apple MLX `nn.Module` matching `ArchitectureSpec` 1-to-1."""
    mx, nn, _, _ = _require_mlx()

    def make_norm(cfg: NormConfig, dim: int) -> Any:
        if cfg.type == "rms_norm":
            return nn.RMSNorm(dim, eps=cfg.eps)
        return nn.LayerNorm(dim, eps=cfg.eps, bias=cfg.bias)

    def apply_act(name: str, x: Any) -> Any:
        if name in ("swiglu", "silu"):
            return nn.silu(x)
        if name in ("geglu_tanh", "gelu_tanh"):
            return nn.gelu_approx(x)
        if name in ("geglu", "gelu"):
            return nn.gelu(x)
        if name == "relu":
            return nn.relu(x)
        raise ValueError(f"Unsupported activation: {name}")

    def apply_rope_fn(
        q: Any,
        k: Any,
        theta: float = 10000.0,
        yarn_scale: float = 1.0,
        style: str = "interleaved",
    ) -> tuple[Any, Any]:
        seq_len = q.shape[2]
        head_dim = q.shape[3]
        inv_freq = 1.0 / (theta ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / head_dim))
        positions = mx.arange(seq_len, dtype=mx.float32) / yarn_scale
        freqs = positions[:, None] * inv_freq[None, :]
        cos = mx.cos(freqs).astype(q.dtype)[None, None, :, :]
        sin = mx.sin(freqs).astype(q.dtype)[None, None, :, :]

        if style == "neox":
            half = head_dim // 2

            def _rot_neox(x: Any) -> Any:
                x1 = x[..., :half]
                x2 = x[..., half:]
                return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

            return _rot_neox(q), _rot_neox(k)

        def _rot(x: Any) -> Any:
            x1 = x[..., 0::2]
            x2 = x[..., 1::2]
            o1 = x1 * cos - x2 * sin
            o2 = x1 * sin + x2 * cos
            return mx.stack([o1, o2], axis=-1).reshape(x.shape)

        return _rot(q), _rot(k)

    def build_causal_mask(seq_len: int, sliding_window: int | None, dtype: Any) -> Any:
        idx = mx.arange(seq_len)
        dist = idx[:, None] - idx[None, :]
        allowed = dist >= 0
        if sliding_window is not None and sliding_window < seq_len:
            allowed = allowed & (dist < sliding_window)
        return mx.where(allowed, mx.array(0.0, dtype=dtype), mx.array(-1e9, dtype=dtype))

    def build_alibi_mask(n_heads: int, seq_len: int, dtype: Any) -> Any:
        closest_pow2 = 2 ** math.floor(math.log2(n_heads))
        base = 2.0 ** (-(2.0 ** -(math.log2(closest_pow2) - 3)))
        slopes = [base**i for i in range(1, closest_pow2 + 1)]
        if closest_pow2 != n_heads:
            extra_base = 2.0 ** (-(2.0 ** -(math.log2(2 * closest_pow2) - 3)))
            for j in range(1, 2 * (n_heads - closest_pow2) + 1, 2):
                slopes.append(extra_base**j)
        slopes_arr = mx.array(slopes, dtype=mx.float32)[:, None, None]
        pos = mx.arange(seq_len, dtype=mx.float32)
        rel = pos[None, :] - pos[:, None]
        causal = build_causal_mask(seq_len, None, mx.float32)
        return (slopes_arr * rel[None, :, :] + causal[None, :, :]).astype(dtype)[None, :, :, :]

    class MLXAttention(nn.Module):
        def __init__(
            self,
            d_model: int,
            cfg: AttentionMixer,
            pos_cfg: PosEncodingConfig,
            norm_eps: float = 1e-5,
        ) -> None:
            super().__init__()
            self.n_heads = cfg.n_heads
            self.n_kv_heads = cfg.n_kv_heads
            self.head_dim = cfg.resolved_head_dim(d_model)
            self.scale = self.head_dim**-0.5
            self.sliding_window = cfg.sliding_window
            self.pos_type = pos_cfg.type
            self.rope_theta = pos_cfg.rope_theta
            self.yarn_scale = pos_cfg.yarn_scale
            self.rope_style = pos_cfg.rope_style
            self.qk_norm = cfg.qk_norm
            self.dropout_p = cfg.dropout
            self.attn_drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else None

            q_dim = self.n_heads * self.head_dim
            kv_dim = self.n_kv_heads * self.head_dim
            self.q_proj = nn.Linear(d_model, q_dim, bias=cfg.bias)
            self.k_proj = nn.Linear(d_model, kv_dim, bias=cfg.bias)
            self.v_proj = nn.Linear(d_model, kv_dim, bias=cfg.bias)
            self.o_proj = nn.Linear(q_dim, d_model, bias=cfg.bias)
            if self.qk_norm:
                self.q_norm = nn.RMSNorm(self.head_dim, eps=norm_eps)
                self.k_norm = nn.RMSNorm(self.head_dim, eps=norm_eps)

        def __call__(self, x: Any) -> Any:
            bsz, seq_len, _ = x.shape
            q = (
                self.q_proj(x)
                .reshape(bsz, seq_len, self.n_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            k = (
                self.k_proj(x)
                .reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            v = (
                self.v_proj(x)
                .reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )

            if self.qk_norm:
                q = self.q_norm(q)
                k = self.k_norm(k)
            if self.pos_type == "rope":
                q, k = apply_rope_fn(q, k, self.rope_theta, self.yarn_scale, self.rope_style)

            mask: Any = "causal"
            if self.pos_type == "alibi":
                mask = build_alibi_mask(self.n_heads, seq_len, x.dtype)
                if self.sliding_window is not None and self.sliding_window < seq_len:
                    mask = mask + build_causal_mask(seq_len, self.sliding_window, x.dtype)
            elif self.sliding_window is not None and self.sliding_window < seq_len:
                mask = build_causal_mask(seq_len, self.sliding_window, x.dtype)

            # Use Metal fused SDPA when dropout is inactive; fallback to manual SDPA for dropout
            if self.attn_drop is not None and self.training:
                if self.n_kv_heads != self.n_heads:
                    rep = self.n_heads // self.n_kv_heads
                    k_exp = mx.repeat(k, rep, axis=1)
                    v_exp = mx.repeat(v, rep, axis=1)
                else:
                    k_exp, v_exp = k, v
                scores = (q @ k_exp.transpose(0, 1, 3, 2)) * self.scale
                if isinstance(mask, str) and mask == "causal":
                    scores = scores + build_causal_mask(seq_len, None, scores.dtype)
                else:
                    scores = scores + mask
                probs = mx.softmax(scores, axis=-1)
                probs = self.attn_drop(probs)
                y = probs @ v_exp
            else:
                y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
            y = y.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.n_heads * self.head_dim)
            return self.o_proj(y)

    class MLXMLA(nn.Module):
        def __init__(
            self,
            d_model: int,
            cfg: MlaMixer,
            pos_cfg: PosEncodingConfig,
            norm_eps: float = 1e-5,
        ) -> None:
            super().__init__()
            self.n_heads = cfg.n_heads
            self.kv_lora_rank = cfg.kv_lora_rank
            self.q_lora_rank = cfg.q_lora_rank
            self.qk_nope_head_dim = cfg.qk_nope_head_dim
            self.qk_rope_head_dim = cfg.qk_rope_head_dim
            self.qk_head_dim = cfg.qk_head_dim
            self.v_head_dim = cfg.v_head_dim
            self.scale = self.qk_head_dim**-0.5
            self.rope_theta = pos_cfg.rope_theta
            self.yarn_scale = pos_cfg.yarn_scale
            self.rope_style = pos_cfg.rope_style
            self.attn_drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else None

            if self.q_lora_rank is None:
                self.q_proj = nn.Linear(d_model, self.n_heads * self.qk_head_dim, bias=cfg.bias)
            else:
                self.q_a_proj = nn.Linear(d_model, self.q_lora_rank, bias=cfg.bias)
                self.q_a_norm = nn.RMSNorm(self.q_lora_rank, eps=norm_eps)
                self.q_b_proj = nn.Linear(
                    self.q_lora_rank, self.n_heads * self.qk_head_dim, bias=False
                )

            self.kv_a_proj_with_mqa = nn.Linear(
                d_model, self.kv_lora_rank + self.qk_rope_head_dim, bias=cfg.bias
            )
            self.kv_a_norm = nn.RMSNorm(self.kv_lora_rank, eps=norm_eps)
            self.kv_b_proj = nn.Linear(
                self.kv_lora_rank,
                self.n_heads * (self.qk_nope_head_dim + self.v_head_dim),
                bias=False,
            )
            self.o_proj = nn.Linear(self.n_heads * self.v_head_dim, d_model, bias=cfg.bias)

        def __call__(self, x: Any) -> Any:
            bsz, seq_len, _ = x.shape
            if self.q_lora_rank is None:
                q = self.q_proj(x)
            else:
                q = self.q_b_proj(self.q_a_norm(self.q_a_proj(x)))
            q = q.reshape(bsz, seq_len, self.n_heads, self.qk_head_dim).transpose(0, 2, 1, 3)
            q_nope = q[..., : self.qk_nope_head_dim]
            q_pe = q[..., self.qk_nope_head_dim :]

            comp = self.kv_a_proj_with_mqa(x)
            c_kv = comp[..., : self.kv_lora_rank]
            k_pe = comp[..., self.kv_lora_rank :]
            kv = self.kv_b_proj(self.kv_a_norm(c_kv)).reshape(
                bsz, seq_len, self.n_heads, self.qk_nope_head_dim + self.v_head_dim
            ).transpose(0, 2, 1, 3)
            k_nope = kv[..., : self.qk_nope_head_dim]
            v = kv[..., self.qk_nope_head_dim :]

            k_pe = k_pe.reshape(bsz, seq_len, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
            q_pe, k_pe = apply_rope_fn(
                q_pe, k_pe, self.rope_theta, self.yarn_scale, self.rope_style
            )
            k_pe = mx.broadcast_to(k_pe, (bsz, self.n_heads, seq_len, self.qk_rope_head_dim))

            q_full = mx.concatenate([q_nope, q_pe], axis=-1)
            k_full = mx.concatenate([k_nope, k_pe], axis=-1)

            use_drop = self.attn_drop is not None and self.training
            if self.qk_head_dim == self.v_head_dim and not use_drop:
                y = mx.fast.scaled_dot_product_attention(
                    q_full, k_full, v, scale=self.scale, mask="causal"
                )
            else:
                scores = (q_full @ k_full.transpose(0, 1, 3, 2)) * self.scale
                scores = scores + build_causal_mask(seq_len, None, x.dtype)
                probs = mx.softmax(scores, axis=-1)
                if use_drop and self.attn_drop is not None:
                    probs = self.attn_drop(probs)
                y = probs @ v

            y = y.transpose(0, 2, 1, 3).reshape(bsz, seq_len, self.n_heads * self.v_head_dim)
            return self.o_proj(y)

    class MLXSelectiveSSM(nn.Module):
        def __init__(self, d_model: int, cfg: SsmMixer) -> None:
            super().__init__()
            self.d_inner = cfg.resolved_d_inner(d_model)
            self.d_state = cfg.d_state
            self.d_conv = cfg.d_conv
            self.dt_rank = cfg.resolved_dt_rank(d_model)

            self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=cfg.bias)
            self.conv1d = nn.Conv1d(
                self.d_inner,
                self.d_inner,
                kernel_size=self.d_conv,
                padding=self.d_conv - 1,
                groups=self.d_inner,
                bias=True,
            )
            self.x_proj = nn.Linear(self.d_inner, self.dt_rank + 2 * self.d_state, bias=False)
            self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
            a_init = mx.broadcast_to(
                mx.arange(1, self.d_state + 1, dtype=mx.float32)[None, :],
                (self.d_inner, self.d_state),
            )
            self.A_log = mx.log(a_init)
            self.D = mx.ones((self.d_inner,), dtype=mx.float32)
            self.out_proj = nn.Linear(self.d_inner, d_model, bias=cfg.bias)

        def __call__(self, x: Any) -> Any:
            bsz, seq_len, _ = x.shape
            xz = self.in_proj(x)
            u = xz[..., : self.d_inner]
            z = xz[..., self.d_inner :]

            u = nn.silu(self.conv1d(u)[:, :seq_len, :])
            x_dbl = self.x_proj(u)
            dt = nn.softplus(self.dt_proj(x_dbl[..., : self.dt_rank]))
            b_mat = x_dbl[..., self.dt_rank : self.dt_rank + self.d_state]
            c_mat = x_dbl[..., self.dt_rank + self.d_state :]

            a_mat = -mx.exp(self.A_log)
            state = mx.zeros((bsz, self.d_inner, self.d_state), dtype=mx.float32)
            outs = []
            for t in range(seq_len):
                dt_t = dt[:, t, :][..., None]
                u_t = u[:, t, :][..., None]
                b_t = b_mat[:, t, :][:, None, :]
                c_t = c_mat[:, t, :][:, None, :]
                state = mx.exp(dt_t * a_mat[None, :, :]) * state + dt_t * b_t * u_t
                y_t = mx.sum(state * c_t, axis=-1) + self.D * u[:, t, :]
                outs.append(y_t.astype(x.dtype))
            y = mx.stack(outs, axis=1) * nn.silu(z)
            return self.out_proj(y)

    class MLXDenseMLP(nn.Module):
        def __init__(self, d_model: int, inter: int, activation: str, bias: bool) -> None:
            super().__init__()
            self.activation = activation
            self.is_gated = activation in ("swiglu", "geglu", "geglu_tanh")
            if self.is_gated:
                self.gate_proj = nn.Linear(d_model, inter, bias=bias)
                self.up_proj = nn.Linear(d_model, inter, bias=bias)
                self.down_proj = nn.Linear(inter, d_model, bias=bias)
            else:
                self.up_proj = nn.Linear(d_model, inter, bias=bias)
                self.down_proj = nn.Linear(inter, d_model, bias=bias)

        def __call__(self, x: Any) -> Any:
            if self.is_gated:
                gated = apply_act(self.activation, self.gate_proj(x)) * self.up_proj(x)
                return self.down_proj(gated)
            return self.down_proj(apply_act(self.activation, self.up_proj(x)))

    class MLXMoE(nn.Module):
        def __init__(self, d_model: int, cfg: MoEFfn) -> None:
            super().__init__()
            self.num_experts = cfg.num_experts
            self.top_k = cfg.top_k
            self.aux_coef = cfg.router_aux_loss_coef
            self.router = nn.Linear(d_model, self.num_experts, bias=False)
            self.experts = [
                MLXDenseMLP(d_model, cfg.intermediate_size, cfg.activation, cfg.bias)
                for _ in range(self.num_experts)
            ]
            self.shared_experts = [
                MLXDenseMLP(
                    d_model, cfg.resolved_shared_intermediate(), cfg.activation, cfg.bias
                )
                for _ in range(cfg.num_shared_experts)
            ]

        def __call__(self, x: Any) -> tuple[Any, Any]:
            logits = self.router(x)
            probs = mx.softmax(logits, axis=-1)
            # Exact Top-K index selection via argpartition (immune to equal-logit ties)
            kth_idx = self.num_experts - self.top_k
            topk_idx = mx.stop_gradient(
                mx.argpartition(logits, kth=kth_idx, axis=-1)[..., kth_idx:]
            )
            topk_vals = mx.take_along_axis(logits, topk_idx, axis=-1)
            topk_weights = mx.softmax(topk_vals.astype(mx.float32), axis=-1).astype(logits.dtype)

            expert_ids = mx.arange(self.num_experts)
            match = mx.stop_gradient(topk_idx[..., None] == expert_ids)  # (B, T, K, E)
            gates = mx.sum(match.astype(logits.dtype) * topk_weights[..., None], axis=-2)
            selected_mask = mx.sum(match.astype(mx.float32), axis=-2)

            out = mx.zeros_like(x)
            for i, exp in enumerate(self.experts):
                out = out + gates[..., i : i + 1] * exp(x)
            for shared in self.shared_experts:
                out = out + shared(x)

            f_i = mx.mean(selected_mask, axis=(0, 1)) / max(1, self.top_k)
            p_i = mx.mean(probs.astype(mx.float32), axis=(0, 1))
            aux = self.aux_coef * self.num_experts * mx.sum(f_i * p_i)
            return out, aux

    class MLXBlock(nn.Module):
        def __init__(self, d_model: int, block: BlockSpec, pos_cfg: PosEncodingConfig) -> None:
            super().__init__()
            self.norm_position = block.norm_position
            self.norm1 = make_norm(block.norm, d_model)
            self.norm2 = make_norm(block.norm, d_model)
            if isinstance(block.mixer, AttentionMixer):
                self.mixer: Any = MLXAttention(d_model, block.mixer, pos_cfg, block.norm.eps)
            elif isinstance(block.mixer, MlaMixer):
                self.mixer = MLXMLA(d_model, block.mixer, pos_cfg, block.norm.eps)
            else:
                self.mixer = MLXSelectiveSSM(d_model, block.mixer)

            self.is_moe = isinstance(block.ffn, MoEFfn)
            if isinstance(block.ffn, MoEFfn):
                self.ffn: Any = MLXMoE(d_model, block.ffn)
            else:
                assert isinstance(block.ffn, DenseFfn)
                self.ffn = MLXDenseMLP(
                    d_model, block.ffn.intermediate_size, block.ffn.activation, block.ffn.bias
                )

        def __call__(self, x: Any) -> tuple[Any, Any | None]:
            aux = None
            if self.norm_position == "pre":
                x = x + self.mixer(self.norm1(x))
                h = self.norm2(x)
                if self.is_moe:
                    ffn_out, aux = self.ffn(h)
                else:
                    ffn_out = self.ffn(h)
                x = x + ffn_out
            else:
                x = self.norm1(x + self.mixer(x))
                if self.is_moe:
                    ffn_out, aux = self.ffn(x)
                else:
                    ffn_out = self.ffn(x)
                x = self.norm2(x + ffn_out)
            return x, aux

    class MoldMLXLLM(nn.Module):
        def __init__(self, arch: ArchitectureSpec) -> None:
            super().__init__()
            self.tie_word_embeddings = arch.tie_word_embeddings
            self.embed_scale = arch.embed_scale
            self.max_seq_len = arch.max_seq_len
            self.vocab_size = arch.vocab_size
            self.tok_emb = nn.Embedding(arch.vocab_size, arch.d_model)
            self.pos_emb = (
                nn.Embedding(arch.max_seq_len, arch.d_model)
                if arch.pos_encoding.type == "learned_abs"
                else None
            )
            self.emb_drop = nn.Dropout(arch.emb_dropout) if arch.emb_dropout > 0.0 else None
            self.blocks = [
                MLXBlock(arch.d_model, blk, arch.pos_encoding)
                for _, _, blk in arch.iter_blocks()
            ]
            self.final_norm = make_norm(arch.final_norm, arch.d_model)
            self.lm_head = (
                None
                if arch.tie_word_embeddings
                else nn.Linear(arch.d_model, arch.vocab_size, bias=False)
            )
            self.gradient_checkpointing = bool(gradient_checkpointing)
            self._init_weights(arch)

        def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
            self.gradient_checkpointing = bool(enabled)

        def _init_weights(self, arch: ArchitectureSpec) -> None:
            std = float(arch.init.std)
            n_layers = max(1, len(self.blocks))
            resid_std = (
                std / math.sqrt(2.0 * n_layers)
                if arch.init.residual_scaling in ("gpt2", "mup")
                else std
            )
            for name, module in self.named_modules():
                if isinstance(module, nn.Linear):
                    is_resid = name.endswith(("o_proj", "out_proj", "down_proj"))
                    w_std = resid_std if is_resid else std
                    module.weight = mx.random.normal(module.weight.shape, scale=w_std)
                    if "bias" in module and module.bias is not None:
                        module.bias = mx.zeros_like(module.bias)
                elif isinstance(module, nn.Embedding):
                    module.weight = mx.random.normal(module.weight.shape, scale=std)

        def __call__(self, input_ids: Any) -> tuple[Any, Any | None]:
            _, seq_len = input_ids.shape
            x = self.tok_emb(input_ids)
            if self.embed_scale is not None:
                x = x * self.embed_scale
            if self.pos_emb is not None:
                x = x + self.pos_emb(mx.arange(seq_len))[None, :, :]
            if self.emb_drop is not None:
                x = self.emb_drop(x)

            total_aux = None
            for blk in self.blocks:
                if self.gradient_checkpointing and self.training:
                    if blk.is_moe:

                        def _ckpt_moe(params: Any, inp: Any, _blk: Any = blk) -> tuple[Any, Any]:
                            _blk.update(params)
                            out_x, out_aux = _blk(inp)
                            return out_x, out_aux

                        x, aux = mx.checkpoint(_ckpt_moe)(blk.trainable_parameters(), x)
                    else:

                        def _ckpt_dense(params: Any, inp: Any, _blk: Any = blk) -> Any:
                            _blk.update(params)
                            out_x, _ = _blk(inp)
                            return out_x

                        x = mx.checkpoint(_ckpt_dense)(blk.trainable_parameters(), x)
                        aux = None
                else:
                    x, aux = blk(x)
                if aux is not None:
                    total_aux = aux if total_aux is None else total_aux + aux

            h = self.final_norm(x)
            logits = h @ self.tok_emb.weight.T if self.lm_head is None else self.lm_head(h)
            return logits, total_aux

    return MoldMLXLLM(spec)


def count_mlx_params(model: Any) -> int:
    _, _, _, tree_flatten = _require_mlx()
    return sum(int(arr.size) for _, arr in tree_flatten(model.parameters()))


def save_mlx_checkpoint(
    checkpoint_dir: Path,
    model: Any,
    spec: ArchitectureSpec,
    model_py: str,
    tokenizer_path: Path,
    step: int,
    tokens_seen: int,
    last_loss: float,
) -> Path:
    """Save MLX weights in PyTorch-compatible `model.safetensors` format."""
    mx, _, _, tree_flatten = _require_mlx()
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    tensors_np: dict[str, np.ndarray] = {}
    for key, arr in tree_flatten(model.parameters()):
        np_arr = np.array(arr.astype(mx.float32), dtype=np.float32, copy=True)
        # Convert MLX Conv1d weight (C_out, K, C_in) -> PyTorch Conv1d (C_out, C_in, K)
        if key.endswith("conv1d.weight") and np_arr.ndim == 3:
            np_arr = np.transpose(np_arr, (0, 2, 1)).copy()
        tensors_np[key] = np_arr

    save_safetensors_np(tensors_np, str(checkpoint_dir / "model.safetensors"))
    spec.save_json(checkpoint_dir / "config.json")
    (checkpoint_dir / "model.py").write_text(model_py, encoding="utf-8")
    (checkpoint_dir / "tokenizer.json").write_bytes(tokenizer_path.read_bytes())
    state = {
        "step": step,
        "tokens_seen": tokens_seen,
        "last_loss": last_loss,
        "architecture_name": spec.name,
        "backend": "mlx_local",
    }
    (checkpoint_dir / "train_state.json").write_text(
        json.dumps(state, indent=2) + "\n", encoding="utf-8"
    )
    return checkpoint_dir


def run_mlx_pretrain(
    spec: ArchitectureSpec,
    shard_dir: str | Path,
    tokenizer_path_or_dir: str | Path,
    config: PretrainRunConfig,
    on_step: Callable[[TrainStepEvent], None] | None = None,
    stop_event: threading.Event | None = None,
) -> TrainRunResult:
    """Execute a native Apple Silicon MLX from-scratch pretraining run."""
    mx, nn, optim, tree_flatten = _require_mlx()
    mx.random.seed(config.seed)
    np_rng = np.random.default_rng(config.seed)

    tok_path = Path(tokenizer_path_or_dir)
    if tok_path.is_dir():
        tok_path = tok_path / "tokenizer.json"
    tokenizer = load_tokenizer(tok_path)

    manifest = load_shard_manifest(shard_dir)
    if manifest.vocab_size > spec.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({manifest.vocab_size}) > spec vocab_size ({spec.vocab_size})."
        )
    shard_cap = (
        manifest.shard_size_tokens - 1
        if manifest.shard_size_tokens is not None
        else config.seq_len
    )
    eff_seq_len = min(config.seq_len, spec.max_seq_len, manifest.val_tokens - 1, shard_cap)
    if eff_seq_len < 4:
        raise ValueError(f"Validation shard too small ({manifest.val_tokens}) for seq_len.")

    train_ds = MemmapTokenDataset.from_manifest(manifest, "train", eff_seq_len)
    val_ds = MemmapTokenDataset.from_manifest(manifest, "val", eff_seq_len)

    def sample_batch(ds: MemmapTokenDataset, rng: np.random.Generator) -> tuple[Any, Any]:
        xs, ys = ds.sample_numpy_batch(rng, config.micro_batch_size, dtype=np.int32)
        return mx.array(xs), mx.array(ys)

    eff_precision: Literal["bf16", "fp16", "fp32"] = (
        "fp32" if config.precision == "auto" else config.precision
    )
    use_ckpt = config.activation_checkpointing == "full"
    model = build_mlx_model(spec, gradient_checkpointing=use_ckpt)
    if eff_precision == "bf16":
        model.set_dtype(mx.bfloat16)
    elif eff_precision == "fp16":
        model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    total_params = count_mlx_params(model)
    model_py = generate_pytorch_project(spec).model_py

    class _SelectiveAdamW(optim.AdamW):
        """AdamW matching PyTorch `_build_adamw`: bias_correction=True, betas=(0.9, 0.95),
        and weight decay applied only to 2D+ weight matrices (not 1D norm/bias tensors)."""

        def apply_single(self, gradient: Any, parameter: Any, state: dict[str, Any]) -> Any:
            if parameter.ndim >= 2 and self.weight_decay > 0.0:
                lr_arr = self.learning_rate.astype(gradient.dtype)
                parameter = parameter * (1 - lr_arr * self.weight_decay)
            return optim.Adam.apply_single(self, gradient, parameter, state)

    optimizer = _SelectiveAdamW(
        learning_rate=config.lr,
        betas=[0.9, 0.95],
        eps=1e-8,
        weight_decay=config.weight_decay,
        bias_correction=True,
    )

    def loss_fn(mdl: Any, x: Any, y: Any) -> Any:
        logits, aux = mdl(x)
        ce = mx.mean(nn.losses.cross_entropy(logits.astype(mx.float32), y))
        return ce + aux.astype(mx.float32) if aux is not None else ce

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    def eval_val() -> float:
        model.eval()
        eval_rng = np.random.default_rng(1337)
        vals = []
        for _ in range(config.eval_batches):
            vx, vy = sample_batch(val_ds, eval_rng)
            logits, _ = model(vx)
            vl = mx.mean(nn.losses.cross_entropy(logits.astype(mx.float32), vy))
            mx.eval(vl)
            vals.append(float(vl.item()))
        model.train()
        return sum(vals) / max(1, len(vals))

    def sample_gen() -> str:
        if config.sample_tokens <= 0:
            return ""
        model.eval()
        enc = tokenizer.encode(config.sample_prompt)
        ids = list(enc.ids or [0])
        for _ in range(config.sample_tokens):
            ctx = mx.array([ids[-spec.max_seq_len :]], dtype=mx.int32)
            logits, _ = model(ctx)
            next_logits = logits[0, -1, :] / 0.8
            next_id = int(mx.random.categorical(next_logits).item())
            ids.append(next_id)
        model.train()
        return tokenizer.decode(ids, skip_special_tokens=True)

    run_dir = Path(config.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = run_dir / "metrics.jsonl"
    spec.save_json(run_dir / "arch.json")
    (run_dir / "run_config.json").write_text(
        config.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )

    from mlx.utils import tree_map

    model.train()
    tokens_per_step = config.micro_batch_size * eff_seq_len * config.grad_accum_steps
    tokens_seen = 0
    events: list[TrainStepEvent] = []
    last_loss = 0.0
    last_val: float | None = None
    stopped_early = False
    completed = 0
    t0 = time.perf_counter()

    for step in range(1, config.max_steps + 1):
        if stop_event is not None and stop_event.is_set():
            stopped_early = True
            break

        st0 = time.perf_counter()
        lr = compute_lr(
            step=step,
            max_steps=config.max_steps,
            base_lr=config.lr,
            min_lr_ratio=config.min_lr_ratio,
            warmup_steps=config.warmup_steps,
            schedule=config.lr_schedule,
            decay_ratio=config.decay_ratio,
        )
        optimizer.learning_rate = lr

        accum_grads: Any = None
        accum_loss = 0.0
        for _ in range(config.grad_accum_steps):
            bx, by = sample_batch(train_ds, np_rng)
            loss, grads = loss_and_grad(model, bx, by)
            mx.eval(loss, grads)
            accum_loss += float(loss.item()) / config.grad_accum_steps
            if config.grad_accum_steps == 1:
                accum_grads = grads
            else:
                scaled_g = tree_map(lambda g: g / config.grad_accum_steps, grads)
                accum_grads = (
                    scaled_g
                    if accum_grads is None
                    else tree_map(lambda a, b: a + b, accum_grads, scaled_g)
                )

        grads, grad_norm_arr = optim.clip_grad_norm(accum_grads, max_norm=config.max_grad_norm)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, grad_norm_arr)

        loss_val = accum_loss
        grad_norm_val = float(grad_norm_arr.item())
        if not math.isfinite(loss_val) or not math.isfinite(grad_norm_val):
            raise RuntimeError(
                f"MLX training diverged at step {step}: loss={loss_val}, "
                f"grad_norm={grad_norm_val}. Try lowering learning rate."
            )
        tokens_seen += tokens_per_step
        dt = max(1e-6, time.perf_counter() - st0)
        elapsed = time.perf_counter() - t0
        last_loss = loss_val
        completed = step

        val_loss: float | None = None
        sample_text: str | None = None
        if step == 1 or step % config.eval_interval == 0 or step == config.max_steps:
            val_loss = eval_val()
            last_val = val_loss
            sample_text = sample_gen() if config.sample_tokens > 0 else None

        ev = TrainStepEvent(
            step=step,
            max_steps=config.max_steps,
            train_loss=round(loss_val, 5),
            val_loss=round(val_loss, 5) if val_loss is not None else None,
            lr=lr,
            grad_norm=round(grad_norm_val, 4),
            tokens_seen=tokens_seen,
            tokens_per_sec=round(tokens_per_step / dt, 1),
            elapsed_sec=round(elapsed, 2),
            sample_text=sample_text,
        )
        events.append(ev)
        with metrics_file.open("a", encoding="utf-8") as fh:
            fh.write(ev.model_dump_json() + "\n")
        if on_step is not None:
            on_step(ev)

        if step % config.checkpoint_interval == 0 and step < config.max_steps:
            save_mlx_checkpoint(
                run_dir / f"checkpoint-{step}",
                model,
                spec,
                model_py,
                tok_path,
                step,
                tokens_seen,
                last_loss,
            )

    final_ckpt = save_mlx_checkpoint(
        run_dir / "checkpoint-final",
        model,
        spec,
        model_py,
        tok_path,
        completed,
        tokens_seen,
        last_loss,
    )

    result = TrainRunResult(
        run_name=config.run_name,
        run_dir=str(run_dir.resolve()),
        checkpoint_dir=str(final_ckpt.resolve()),
        device="mlx-metal",
        precision=eff_precision,
        total_params=total_params,
        steps_completed=completed,
        final_train_loss=round(last_loss, 5),
        final_val_loss=round(last_val, 5) if last_val is not None else None,
        tokens_seen=tokens_seen,
        elapsed_sec=round(time.perf_counter() - t0, 2),
        stopped_early=stopped_early,
        metrics=events,
    )
    (run_dir / "result.json").write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return result


def _load_safetensors_into_mlx(
    model: Any,
    spec: ArchitectureSpec,
    weights_path: Path,
    mlx_dtype: Any,
) -> None:
    """Load PyTorch/Mold `model.safetensors` weights into a `MoldMLXLLM` cleanly."""
    mx, _, _, _ = _require_mlx()
    raw = load_safetensors_np(str(weights_path))
    items: list[tuple[str, Any]] = []
    for key, arr in raw.items():
        target_key = key
        if spec.tie_word_embeddings and key == "lm_head.weight" and "tok_emb.weight" not in raw:
            target_key = "tok_emb.weight"
        elif spec.tie_word_embeddings and key == "lm_head.weight":
            continue
        np_arr = arr
        if target_key.endswith("conv1d.weight") and np_arr.ndim == 3:
            np_arr = np.transpose(np_arr, (0, 2, 1)).copy()
        items.append((target_key, mx.array(np_arr).astype(mlx_dtype)))
    model.load_weights(items, strict=False)
    mx.eval(model.parameters())


def run_mlx_sft(
    checkpoint_dir: str | Path,
    output_dir: str | Path,
    examples: list[Any] | None = None,
    max_steps: int = 20,
    lr: float = 3e-4,
    lora: Any | None = None,
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "bf16",
    grad_accum_steps: int = 1,
    activation_checkpointing: bool = False,
    stop_event: threading.Event | None = None,
    chat_template: str | None = None,
) -> Any:
    """Native Apple Silicon MLX prompt-masked SFT (BF16 / FP32, LoRA or Full) for 2B+ models."""
    from mlx.utils import tree_map

    from mold_runtime.export import DEFAULT_MOLD_CHAT_TEMPLATE
    from mold_runtime.lora import LoraSummary
    from mold_runtime.posttrain import (
        SAMPLE_SFT_DATA,
        PostTrainResult,
        PostTrainStepMetric,
    )
    from mold_runtime.tokenizer import EOS_TOKEN

    mx, nn, optim, tree_flatten = _require_mlx()
    t0 = time.perf_counter()
    ckpt_path = Path(checkpoint_dir)
    for required in ("config.json", "model.safetensors", "tokenizer.json"):
        if not (ckpt_path / required).is_file():
            raise FileNotFoundError(
                f"Checkpoint is missing required file '{required}': {ckpt_path}"
            )

    spec = ArchitectureSpec.from_json_file(ckpt_path / "config.json")
    tok_path = ckpt_path / "tokenizer.json"
    tokenizer = load_tokenizer(tok_path)
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    data = examples or SAMPLE_SFT_DATA

    eff_precision: Literal["bf16", "fp16", "fp32"] = (
        "bf16" if precision == "auto" else precision
    )
    dtype_map = {"bf16": mx.bfloat16, "fp16": mx.float16, "fp32": mx.float32}
    mlx_dtype = dtype_map[eff_precision]

    model = build_mlx_model(spec, gradient_checkpointing=activation_checkpointing)
    model.set_dtype(mlx_dtype)
    _load_safetensors_into_mlx(model, spec, ckpt_path / "model.safetensors", mlx_dtype)
    model_py = generate_pytorch_project(spec).model_py

    class MLXLoRALinear(nn.Module):
        def __init__(self, base: Any, rank: int, alpha: float, dropout: float = 0.0) -> None:
            super().__init__()
            out_f, in_f = base.weight.shape
            self.base = base
            self.base.freeze()
            self.rank = rank
            self.scaling = float(alpha) / float(rank)
            self.lora_A = (
                mx.random.normal((rank, in_f), scale=1.0 / math.sqrt(max(1, in_f)))
                .astype(base.weight.dtype)
            )
            self.lora_B = mx.zeros((out_f, rank), dtype=base.weight.dtype)
            self.drop = nn.Dropout(dropout) if dropout > 0.0 else None

        def __call__(self, x: Any) -> Any:
            out = self.base(x)
            h = self.drop(x) if self.drop is not None else x
            delta = (h @ self.lora_A.T) @ self.lora_B.T
            return out + delta * self.scaling

        def merged_linear(self) -> Any:
            w = self.base.weight.astype(mx.float32) + (
                self.lora_B.astype(mx.float32) @ self.lora_A.astype(mx.float32)
            ) * self.scaling
            out_f, in_f = w.shape
            has_bias = "bias" in self.base and self.base.bias is not None
            merged = nn.Linear(in_f, out_f, bias=has_bias)
            merged.weight = w.astype(self.base.weight.dtype)
            if has_bias:
                merged.bias = self.base.bias
            return merged

    lora_summary: LoraSummary | None = None
    adapted_pairs: list[tuple[Any, str, str]] = []
    if lora is not None:
        model.freeze()
        targets = set(lora.target_modules)
        for mod_name, module in model.named_modules():
            if not mod_name:
                continue
            for attr_name, child in list(module.children().items()):
                if isinstance(child, nn.Linear) and attr_name in targets:
                    wrapped = MLXLoRALinear(child, lora.rank, lora.alpha, lora.dropout)
                    setattr(module, attr_name, wrapped)
                    adapted_pairs.append((module, attr_name, f"{mod_name}.{attr_name}"))
        if not adapted_pairs:
            raise ValueError(
                f"No linear layers matched LoRA target_modules={lora.target_modules}."
            )
        mx.eval(model.parameters())
        total_p = count_mlx_params(model)
        trainable_p = sum(int(arr.size) for _, arr in tree_flatten(model.trainable_parameters()))
        lora_summary = LoraSummary(
            rank=lora.rank,
            alpha=lora.alpha,
            adapted_modules=len(adapted_pairs),
            trainable_params=trainable_p,
            total_params=total_p,
            trainable_pct=round((trainable_p / max(1, total_p)) * 100.0, 3),
        )

    optimizer = optim.AdamW(
        learning_rate=lr, betas=[0.9, 0.95], eps=1e-8, weight_decay=0.01, bias_correction=True
    )

    def masked_sft_loss(mdl: Any, x: Any, y: Any, mask: Any) -> Any:
        logits, _ = mdl(x)
        per_tok = nn.losses.cross_entropy(logits.astype(mx.float32), y, reduction="none")
        denom = mx.maximum(mx.sum(mask), mx.array(1.0, dtype=mx.float32))
        return mx.sum(per_tok * mask) / denom

    loss_and_grad = nn.value_and_grad(model, masked_sft_loss)

    accum_steps = max(1, int(grad_accum_steps))
    metrics: list[PostTrainStepMetric] = []
    data_cursor = 0
    model.train()

    for step in range(1, max_steps + 1):
        if stop_event is not None and stop_event.is_set():
            break
        accum_grads: Any = None
        accum_loss = 0.0
        valid_micros = 0

        for _ in range(accum_steps):
            ex = data[data_cursor % len(data)]
            data_cursor += 1
            p_ids = tokenizer.encode(ex.prompt).ids
            r_ids = tokenizer.encode(ex.response).ids + ([eos_id] if eos_id is not None else [])
            if not r_ids:
                continue
            full = (p_ids + r_ids)[: spec.max_seq_len]
            if len(full) < 2:
                continue
            mask_until = max(0, len(p_ids) - 1)
            if mask_until >= len(full) - 1:
                continue

            x_arr = mx.array([full[:-1]], dtype=mx.int32)
            y_arr = mx.array([full[1:]], dtype=mx.int32)
            m_np = np.ones((1, len(full) - 1), dtype=np.float32)
            if mask_until > 0:
                m_np[:, :mask_until] = 0.0
            m_arr = mx.array(m_np)

            loss, grads = loss_and_grad(model, x_arr, y_arr, m_arr)
            mx.eval(loss, grads)
            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                raise RuntimeError(
                    f"MLX SFT diverged at step {step}: non-finite loss ({loss_val}). "
                    "Try lowering learning rate or using fp32."
                )
            accum_loss += loss_val
            valid_micros += 1
            accum_grads = (
                grads
                if accum_grads is None
                else tree_map(lambda a, b: a + b, accum_grads, grads)
            )

        if valid_micros == 0 or accum_grads is None:
            continue
        if valid_micros > 1:
            inv_n = 1.0 / valid_micros
            accum_grads = tree_map(lambda g, _s=inv_n: g * _s, accum_grads)
        clipped_grads, _ = optim.clip_grad_norm(accum_grads, max_norm=1.0)
        optimizer.update(model, clipped_grads)
        mx.eval(model.parameters(), optimizer.state)
        metrics.append(PostTrainStepMetric(step=step, loss=round(accum_loss / valid_micros, 5)))

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir: Path | None = None
    if lora is not None and adapted_pairs:
        adapter_dir = out_dir / "lora_adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        adapter_tensors: dict[str, np.ndarray] = {}
        for parent_mod, attr_name, full_name in adapted_pairs:
            lora_mod = getattr(parent_mod, attr_name)
            adapter_tensors[f"{full_name}.lora_A"] = np.array(
                lora_mod.lora_A.astype(mx.float32), dtype=np.float32, copy=True
            )
            adapter_tensors[f"{full_name}.lora_B"] = np.array(
                lora_mod.lora_B.astype(mx.float32), dtype=np.float32, copy=True
            )
            setattr(parent_mod, attr_name, lora_mod.merged_linear())
        save_safetensors_np(adapter_tensors, str(adapter_dir / "adapter.safetensors"))
        (adapter_dir / "adapter_config.json").write_text(
            lora.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        mx.eval(model.parameters())

    final_loss = metrics[-1].loss if metrics else 0.0
    saved_ckpt = save_mlx_checkpoint(
        out_dir / "checkpoint-final",
        model,
        spec,
        model_py,
        tok_path,
        len(metrics),
        0,
        final_loss,
    )
    # Persist chat template metadata cleanly onto the SFT checkpoint
    resolved_tmpl: str | None = None
    if chat_template is not None and chat_template.strip():
        stripped = chat_template.strip()
        if stripped.lower() == "default":
            resolved_tmpl = DEFAULT_MOLD_CHAT_TEMPLATE
        elif Path(stripped).is_file():
            resolved_tmpl = Path(stripped).read_text(encoding="utf-8")
        else:
            resolved_tmpl = chat_template
    elif (ckpt_path / "chat_template.jinja").is_file():
        resolved_tmpl = (ckpt_path / "chat_template.jinja").read_text(encoding="utf-8")
    if resolved_tmpl is not None:
        (saved_ckpt / "chat_template.jinja").write_text(resolved_tmpl, encoding="utf-8")
    if (ckpt_path / "tokenizer_config.json").is_file():
        (saved_ckpt / "tokenizer_config.json").write_bytes(
            (ckpt_path / "tokenizer_config.json").read_bytes()
        )

    return PostTrainResult(
        method="sft",
        checkpoint_dir=str(saved_ckpt.resolve()),
        adapter_dir=str(adapter_dir.resolve()) if adapter_dir else None,
        device="mlx-metal",
        precision=eff_precision,
        steps_completed=len(metrics),
        initial_loss=metrics[0].loss if metrics else 0.0,
        final_loss=final_loss,
        final_aux_metric=0.0,
        lora=lora_summary,
        elapsed_sec=round(time.perf_counter() - t0, 2),
        metrics=metrics,
    )
