"""Declarative `mold.yaml` project & pipeline IR.

Focused on from-scratch pretraining in M1-M3, while keeping the `ModelSourceConfig`
and `ArtifactRef` contract clean for future pretrained fine-tuning, post-training,
and quantization plugins.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, Field


class ArtifactRef(BaseModel):
    kind: Literal["dataset_raw", "tokenizer", "dataset_shard", "checkpoint", "export"]
    path: str
    sha256: str | None = None


class ModelSourceConfig(BaseModel):
    source: Literal["scratch", "pretrained"] = "scratch"
    arch: str = "./arch.json"
    pretrained_uri: str | None = None  # Reserved for M4 open-weight import


class TokenizerStageConfig(BaseModel):
    stage: Literal["tokenizer_train"] = "tokenizer_train"
    type: Literal["bpe", "unigram"] = "bpe"
    vocab_size: int = Field(default=32768, gt=0)
    input: str = "./data/raw/*.parquet"
    output: str = "./tokenizer"


class DataPrepStageConfig(BaseModel):
    stage: Literal["data_prep"] = "data_prep"
    seq_len: int = Field(default=2048, gt=0)
    format: Literal["memmap_uint16", "memmap_uint32"] = "memmap_uint16"
    input: str = "./data/raw/*.parquet"
    output: str = "./data/shards"


class PretrainStageConfig(BaseModel):
    stage: Literal["pretrain"] = "pretrain"
    backend: Literal["pytorch_local", "mlx_local"] = "pytorch_local"
    precision: Literal["bf16", "fp16", "fp32"] = "bf16"
    optimizer: Literal["adamw", "adamw_8bit", "sgd"] = "adamw"
    lr: float = Field(default=3e-4, gt=0)
    lr_schedule: Literal["cosine", "wsd", "constant"] = "wsd"
    micro_batch_size: int = Field(default=4, gt=0)
    grad_accum_steps: int = Field(default=8, gt=0)
    max_tokens: int = Field(default=3_000_000_000, gt=0)
    eval_interval: int = Field(default=500, gt=0)
    checkpoint_interval: int = Field(default=1000, gt=0)


class LoraStageParams(BaseModel):
    enabled: bool = True
    rank: int = Field(default=8, ge=1)
    alpha: float = Field(default=16.0, gt=0)
    dropout: float = Field(default=0.0, ge=0.0, lt=1.0)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


class SftStageConfig(BaseModel):
    stage: Literal["sft"] = "sft"
    dataset: str = "./data/sft.jsonl"
    lr: float = Field(default=2e-4, gt=0)
    max_steps: int = Field(default=100, ge=1)
    lora: LoraStageParams = Field(default_factory=LoraStageParams)


class DpoStageConfig(BaseModel):
    stage: Literal["dpo"] = "dpo"
    dataset: str = "./data/dpo.jsonl"
    beta: float = Field(default=0.1, gt=0)
    lr: float = Field(default=5e-5, gt=0)
    max_steps: int = Field(default=100, ge=1)
    lora: LoraStageParams = Field(default_factory=LoraStageParams)


class GrpoStageConfig(BaseModel):
    stage: Literal["grpo"] = "grpo"
    dataset: str = "./data/grpo.jsonl"
    group_size: int = Field(default=4, ge=2)
    kl_coef: float = Field(default=0.04, ge=0.0)
    clip_eps: float = Field(default=0.2, gt=0.0, lt=1.0)
    lr: float = Field(default=5e-5, gt=0)
    max_steps: int = Field(default=50, ge=1)
    lora: LoraStageParams = Field(default_factory=LoraStageParams)


class ExportStageConfig(BaseModel):
    stage: Literal["export"] = "export"
    targets: list[Literal["safetensors", "gguf_f16", "gguf_q8_0", "gguf_q4_k_m"]] = Field(
        default_factory=lambda: ["safetensors"]
    )
    output: str = "./exports"


StageConfig = Annotated[
    TokenizerStageConfig
    | DataPrepStageConfig
    | PretrainStageConfig
    | SftStageConfig
    | DpoStageConfig
    | GrpoStageConfig
    | ExportStageConfig,
    Field(discriminator="stage"),
]


class MoldProjectSpec(BaseModel):
    project: str = Field(min_length=1)
    version: str = "0.1"
    model: ModelSourceConfig = Field(default_factory=ModelSourceConfig)
    pipeline: list[StageConfig] = Field(default_factory=list)

    def to_yaml(self) -> str:
        return yaml.safe_dump(
            self.model_dump(mode="json", exclude_none=True),
            sort_keys=False,
            allow_unicode=True,
        )

    def save_yaml(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_yaml(), encoding="utf-8")
        return target

    @classmethod
    def from_yaml_file(cls, path: str | Path) -> MoldProjectSpec:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)
