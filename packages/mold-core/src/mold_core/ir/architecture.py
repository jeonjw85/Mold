"""2-Layer Architecture Graph IR for generative LLMs.

Layer 1 (Macro): TokenEmbedding -> repeated BlockStages (uniform or hybrid patterns)
                 -> FinalNorm -> LMHead (with optional weight tying).
Layer 2 (Block): Each BlockSpec combines a Mixer (Attention or SSM) and an FFN
                 (Dense or MoE) with explicit normalization and positional settings.

Note on validation separation:
- Structural/positivity bounds live in Pydantic fields so specs stay well-typed.
- Semantic legality & hardware efficiency checks (e.g. d_model % n_heads == 0,
  n_heads % n_kv_heads == 0, Tensor Core alignment) live in `mold_core.analyzer.linter`
  so visual editors can load and diagnose temporarily invalid drafts cleanly.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field


class NormConfig(BaseModel):
    type: Literal["rms_norm", "layer_norm"] = "rms_norm"
    eps: float = Field(default=1e-5, gt=0)
    bias: bool = False


class PosEncodingConfig(BaseModel):
    type: Literal["rope", "learned_abs", "alibi", "none"] = "rope"
    rope_theta: float = Field(default=10000.0, gt=0)
    yarn_scale: float = Field(default=1.0, ge=1.0)
    rope_style: Literal["interleaved", "neox"] = "interleaved"


class InitConfig(BaseModel):
    std: float = Field(default=0.02, gt=0)
    residual_scaling: Literal["none", "gpt2", "mup"] = "gpt2"


class AttentionMixer(BaseModel):
    type: Literal["attention"] = "attention"
    n_heads: int = Field(gt=0)
    n_kv_heads: int = Field(gt=0)
    head_dim: int | None = Field(default=None, gt=0)
    bias: bool = False
    qk_norm: bool = False
    sliding_window: int | None = Field(default=None, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)

    def resolved_head_dim(self, d_model: int) -> int:
        if self.head_dim is not None:
            return self.head_dim
        return max(1, d_model // self.n_heads)

    @property
    def attention_kind(self) -> Literal["MHA", "GQA", "MQA"]:
        if self.n_kv_heads == self.n_heads:
            return "MHA"
        if self.n_kv_heads == 1:
            return "MQA"
        return "GQA"


class MlaMixer(BaseModel):
    """DeepSeek-V2/V3 Multi-Head Latent Attention with compressed KV cache & decoupled RoPE."""

    type: Literal["mla"] = "mla"
    n_heads: int = Field(gt=0)
    kv_lora_rank: int = Field(default=128, gt=0)
    q_lora_rank: int | None = Field(default=256, gt=0)
    qk_nope_head_dim: int = Field(default=48, gt=0)
    qk_rope_head_dim: int = Field(default=16, gt=0)
    v_head_dim: int = Field(default=64, gt=0)
    bias: bool = False
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim


class SsmMixer(BaseModel):
    """Selective State Space (Mamba-1 style) sequence mixer in pure PyTorch."""

    type: Literal["ssm"] = "ssm"
    expand: int = Field(default=2, gt=0)
    d_state: int = Field(default=16, gt=0)
    d_conv: int = Field(default=4, ge=1)
    dt_rank: int | None = Field(default=None, gt=0)
    bias: bool = False

    def resolved_d_inner(self, d_model: int) -> int:
        return d_model * self.expand

    def resolved_dt_rank(self, d_model: int) -> int:
        if self.dt_rank is not None:
            return self.dt_rank
        return math.ceil(d_model / 16)


MixerSpec = Annotated[AttentionMixer | MlaMixer | SsmMixer, Field(discriminator="type")]


ActivationName = Literal["swiglu", "geglu", "geglu_tanh", "gelu", "gelu_tanh", "relu", "silu"]


class DenseFfn(BaseModel):
    type: Literal["dense"] = "dense"
    activation: ActivationName = "swiglu"
    intermediate_size: int = Field(gt=0)
    bias: bool = False

    @property
    def is_gated(self) -> bool:
        return self.activation in ("swiglu", "geglu", "geglu_tanh")


class MoEFfn(BaseModel):
    type: Literal["moe"] = "moe"
    activation: ActivationName = "swiglu"
    intermediate_size: int = Field(gt=0)
    num_experts: int = Field(gt=0)
    top_k: int = Field(gt=0)
    num_shared_experts: int = Field(default=0, ge=0)
    shared_intermediate_size: int | None = Field(default=None, gt=0)
    router_aux_loss_coef: float = Field(default=0.01, ge=0.0)
    bias: bool = False

    @property
    def is_gated(self) -> bool:
        return self.activation in ("swiglu", "geglu", "geglu_tanh")

    def resolved_shared_intermediate(self) -> int:
        return self.shared_intermediate_size or self.intermediate_size


FfnSpec = Annotated[DenseFfn | MoEFfn, Field(discriminator="type")]


class BlockSpec(BaseModel):
    name: str = "block"
    norm_position: Literal["pre", "post"] = "pre"
    norm: NormConfig = Field(default_factory=NormConfig)
    mixer: MixerSpec
    ffn: FfnSpec


class BlockStage(BaseModel):
    """Macro stage repeating an ordered sequence of blocks `repeat` times.

    Uniform transformers use a single block with `repeat=N`.
    Hybrid models (e.g. 3 Attention + 1 SSM repeated 6x) express the repeating cycle directly.
    """

    name: str = "backbone"
    repeat: int = Field(default=1, ge=1)
    blocks: list[BlockSpec] = Field(min_length=1)


class ArchitectureSpec(BaseModel):
    schema_version: str = "0.1"
    name: str = Field(min_length=1)
    description: str = ""
    vocab_size: int = Field(gt=0)
    max_seq_len: int = Field(gt=0)
    d_model: int = Field(gt=0)
    tie_word_embeddings: bool = True
    embed_scale: float | None = Field(default=None, gt=0)
    emb_dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    pos_encoding: PosEncodingConfig = Field(default_factory=PosEncodingConfig)
    final_norm: NormConfig = Field(default_factory=NormConfig)
    init: InitConfig = Field(default_factory=InitConfig)
    stages: list[BlockStage] = Field(min_length=1)

    @property
    def total_layers(self) -> int:
        return sum(stage.repeat * len(stage.blocks) for stage in self.stages)

    def iter_blocks(self) -> Iterator[tuple[int, str, BlockSpec]]:
        """Yield `(global_layer_idx, stage_name, block_spec)` in execution order."""
        idx = 0
        for stage in self.stages:
            for _ in range(stage.repeat):
                for block in stage.blocks:
                    yield idx, stage.name, block
                    idx += 1

    def to_json(self, indent: int = 2) -> str:
        return self.model_dump_json(indent=indent)

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json() + "\n", encoding="utf-8")
        return target

    @classmethod
    def from_json_file(cls, path: str | Path) -> ArchitectureSpec:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)
