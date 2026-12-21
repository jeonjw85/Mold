"""Open-weight Hugging Face config & Safetensors importer (`source: pretrained`).

Supports Llama / Mistral / Qwen2 / Qwen3 / Gemma / GPT-2 configs and remaps standard
Hugging Face Llama/Qwen/Mistral Safetensors weights into native Mold checkpoints.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, Field
from safetensors import safe_open
from safetensors.torch import load_model, save_file

from mold_core.codegen import generate_pytorch_project
from mold_core.ir import (
    ArchitectureSpec,
    AttentionMixer,
    BlockSpec,
    BlockStage,
    DenseFfn,
    InitConfig,
    NormConfig,
    PosEncodingConfig,
)
from mold_runtime.train import instantiate_model_from_spec


class PretrainedImportResult(BaseModel):
    model_type: str
    architecture_name: str
    checkpoint_dir: str
    total_params: int
    mapped_tensors: int
    skipped_tensors: list[str]
    warnings: list[str] = Field(default_factory=list)


def import_hf_config(hf_cfg: dict[str, Any], name: str | None = None) -> ArchitectureSpec:
    """Convert a Hugging Face `config.json` dict into a native Mold `ArchitectureSpec`."""
    model_type = str(hf_cfg.get("model_type", "llama")).lower()
    if model_type in ("gemma2", "gemma3"):
        raise ValueError(
            f"HF model_type='{model_type}' (logit softcapping & extra post-norms) is not yet "
            "supported for exact weight import. Supported families: llama, mistral, qwen2, "
            "qwen3, gemma, gpt2."
        )
    arch_name = name or str(hf_cfg.get("_name_or_path", f"hf-{model_type}")).split("/")[-1]

    if model_type == "gpt2":
        try:
            d_model = int(hf_cfg["n_embd"])
            n_layers = int(hf_cfg["n_layer"])
            n_heads = int(hf_cfg["n_head"])
            vocab_size = int(hf_cfg["vocab_size"])
        except KeyError as exc:
            raise ValueError(f"Incomplete GPT-2 config.json: missing required key {exc}") from exc
        inter = int(hf_cfg.get("n_inner") or 4 * d_model)
        eps = float(hf_cfg.get("layer_norm_epsilon", 1e-5))
        gpt2_act_raw = str(hf_cfg.get("activation_function", "gelu_new")).lower()
        gpt2_act = (
            "gelu_tanh"
            if ("tanh" in gpt2_act_raw or "new" in gpt2_act_raw)
            else "gelu"
        )
        return ArchitectureSpec(
            name=arch_name,
            description=f"Imported Hugging Face GPT-2 config ({n_layers}L, d={d_model})",
            vocab_size=vocab_size,
            max_seq_len=int(hf_cfg.get("n_positions", 1024)),
            d_model=d_model,
            tie_word_embeddings=bool(hf_cfg.get("tie_word_embeddings", True)),
            pos_encoding=PosEncodingConfig(type="learned_abs"),
            final_norm=NormConfig(type="layer_norm", eps=eps, bias=True),
            init=InitConfig(std=float(hf_cfg.get("initializer_range", 0.02))),
            stages=[
                BlockStage(
                    name="gpt2_blocks",
                    repeat=n_layers,
                    blocks=[
                        BlockSpec(
                            name="decoder",
                            norm_position="pre",
                            norm=NormConfig(type="layer_norm", eps=eps, bias=True),
                            mixer=AttentionMixer(n_heads=n_heads, n_kv_heads=n_heads, bias=True),
                            ffn=DenseFfn(activation=gpt2_act, intermediate_size=inter, bias=True),
                        )
                    ],
                )
            ],
        )

    # Standard Llama / Mistral / Qwen2 / Qwen3 / Gemma decoder-only family
    try:
        d_model = int(hf_cfg["hidden_size"])
        n_layers = int(hf_cfg["num_hidden_layers"])
        n_heads = int(hf_cfg["num_attention_heads"])
        inter = int(hf_cfg["intermediate_size"])
        vocab_size = int(hf_cfg["vocab_size"])
    except KeyError as exc:
        raise ValueError(
            f"Unsupported or incomplete HF config for model_type='{model_type}': "
            f"missing required key {exc}"
        ) from exc
    n_kv_heads = int(hf_cfg.get("num_key_value_heads", n_heads))
    head_dim = hf_cfg.get("head_dim")
    max_seq = int(hf_cfg.get("max_position_embeddings", 4096))
    rms_eps = float(hf_cfg.get("rms_norm_eps", 1e-6))
    rope_theta = float(hf_cfg.get("rope_theta", 10000.0))
    attn_bias = bool(hf_cfg.get("attention_bias", model_type == "qwen2"))
    mlp_bias = bool(hf_cfg.get("mlp_bias", False))
    qk_norm = model_type in ("qwen3",)
    sliding_window = hf_cfg.get("sliding_window")
    if sliding_window is not None and int(sliding_window) >= max_seq:
        sliding_window = None

    act_raw = str(hf_cfg.get("hidden_act", "silu")).lower()
    if "gelu" in act_raw:
        act = (
            "geglu_tanh"
            if ("tanh" in act_raw or "new" in act_raw or model_type == "gemma")
            else "geglu"
        )
    else:
        act = "swiglu"
    embed_scale = math.sqrt(d_model) if model_type == "gemma" else None

    return ArchitectureSpec(
        name=arch_name,
        description=(
            f"Imported HF `{model_type}` ({n_layers}L, d={d_model}, GQA {n_heads}/{n_kv_heads})"
        ),
        vocab_size=vocab_size,
        max_seq_len=max_seq,
        d_model=d_model,
        tie_word_embeddings=bool(hf_cfg.get("tie_word_embeddings", False)),
        embed_scale=embed_scale,
        pos_encoding=PosEncodingConfig(
            type="rope", rope_theta=rope_theta, rope_style="neox"
        ),
        final_norm=NormConfig(type="rms_norm", eps=rms_eps),
        init=InitConfig(std=float(hf_cfg.get("initializer_range", 0.02))),
        stages=[
            BlockStage(
                name=f"{model_type}_blocks",
                repeat=n_layers,
                blocks=[
                    BlockSpec(
                        name="decoder",
                        norm_position="pre",
                        norm=NormConfig(type="rms_norm", eps=rms_eps),
                        mixer=AttentionMixer(
                            n_heads=n_heads,
                            n_kv_heads=n_kv_heads,
                            head_dim=int(head_dim) if head_dim is not None else None,
                            bias=attn_bias,
                            qk_norm=qk_norm,
                            sliding_window=int(sliding_window) if sliding_window else None,
                        ),
                        ffn=DenseFfn(activation=act, intermediate_size=inter, bias=mlp_bias),
                    )
                ],
            )
        ],
    )


_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_GPT2_LAYER_RE = re.compile(r"^(?:transformer\.)?h\.(\d+)\.(.+)$")


def _remap_gpt2_tensor(
    hf_key: str, tensor: torch.Tensor, tied: bool
) -> dict[str, torch.Tensor] | None:
    """Map HF GPT-2 (Conv1D transposed + fused QKV) tensor into Mold `nn.Linear` layout."""
    key = hf_key.removeprefix("transformer.")
    if key == "wte.weight":
        return {"tok_emb.weight": tensor}
    if key == "wpe.weight":
        return {"pos_emb.weight": tensor}
    if key == "ln_f.weight":
        return {"final_norm.weight": tensor}
    if key == "ln_f.bias":
        return {"final_norm.bias": tensor}
    if key == "lm_head.weight":
        return None if tied else {"lm_head.weight": tensor}

    m = _GPT2_LAYER_RE.match(hf_key)
    if not m:
        return None
    layer_idx, rest = m.group(1), m.group(2)
    if rest in ("attn.bias", "attn.masked_bias"):
        return None
    direct = {
        "ln_1.weight": f"blocks.{layer_idx}.norm1.weight",
        "ln_1.bias": f"blocks.{layer_idx}.norm1.bias",
        "ln_2.weight": f"blocks.{layer_idx}.norm2.weight",
        "ln_2.bias": f"blocks.{layer_idx}.norm2.bias",
        "attn.c_proj.bias": f"blocks.{layer_idx}.mixer.o_proj.bias",
        "mlp.c_fc.bias": f"blocks.{layer_idx}.ffn.up_proj.bias",
        "mlp.c_proj.bias": f"blocks.{layer_idx}.ffn.down_proj.bias",
    }
    if rest in direct:
        return {direct[rest]: tensor}
    if rest == "attn.c_attn.weight":
        # Conv1D shape (d_model, 3 * d_model) -> 3x Linear (d_model, d_model)
        q, k, v = tensor.chunk(3, dim=1)
        return {
            f"blocks.{layer_idx}.mixer.q_proj.weight": q.T.contiguous(),
            f"blocks.{layer_idx}.mixer.k_proj.weight": k.T.contiguous(),
            f"blocks.{layer_idx}.mixer.v_proj.weight": v.T.contiguous(),
        }
    if rest == "attn.c_attn.bias":
        q, k, v = tensor.chunk(3, dim=0)
        return {
            f"blocks.{layer_idx}.mixer.q_proj.bias": q.contiguous(),
            f"blocks.{layer_idx}.mixer.k_proj.bias": k.contiguous(),
            f"blocks.{layer_idx}.mixer.v_proj.bias": v.contiguous(),
        }
    if rest == "attn.c_proj.weight":
        return {f"blocks.{layer_idx}.mixer.o_proj.weight": tensor.T.contiguous()}
    if rest == "mlp.c_fc.weight":
        return {f"blocks.{layer_idx}.ffn.up_proj.weight": tensor.T.contiguous()}
    if rest == "mlp.c_proj.weight":
        return {f"blocks.{layer_idx}.ffn.down_proj.weight": tensor.T.contiguous()}
    return None


def _map_hf_key_to_mold(hf_key: str, tied: bool) -> str | None:
    if hf_key == "model.embed_tokens.weight":
        return "tok_emb.weight"
    if hf_key == "model.norm.weight":
        return "final_norm.weight"
    if hf_key == "lm_head.weight":
        return None if tied else "lm_head.weight"

    m = _LAYER_RE.match(hf_key)
    if not m:
        return None
    layer_idx, rest = m.group(1), m.group(2)
    direct = {
        "input_layernorm.weight": f"blocks.{layer_idx}.norm1.weight",
        "post_attention_layernorm.weight": f"blocks.{layer_idx}.norm2.weight",
        "self_attn.q_norm.weight": f"blocks.{layer_idx}.mixer.q_norm.weight",
        "self_attn.k_norm.weight": f"blocks.{layer_idx}.mixer.k_norm.weight",
    }
    if rest in direct:
        return direct[rest]
    if rest.startswith("self_attn."):
        sub = rest.removeprefix("self_attn.")
        return f"blocks.{layer_idx}.mixer.{sub}"
    if rest.startswith("mlp."):
        sub = rest.removeprefix("mlp.")
        return f"blocks.{layer_idx}.ffn.{sub}"
    return None


def import_hf_checkpoint(
    source_dir_or_repo: str | Path,
    output_dir: str | Path,
    name: str | None = None,
) -> PretrainedImportResult:
    """Import a local Hugging Face directory (or HF Hub repo ID) into a Mold checkpoint."""
    src_path = Path(source_dir_or_repo)
    if not src_path.is_dir():
        from huggingface_hub import snapshot_download

        downloaded = snapshot_download(
            repo_id=str(source_dir_or_repo),
            allow_patterns=[
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "*.safetensors",
            ],
        )
        src_path = Path(downloaded)

    cfg_path = src_path / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"HF config.json not found in {src_path}")
    hf_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_type = str(hf_cfg.get("model_type", "llama")).lower()
    spec = import_hf_config(hf_cfg, name=name)

    shard_files = sorted(src_path.glob("*.safetensors"))
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors files found in {src_path}")

    remapped: dict[str, Any] = {}
    skipped: list[str] = []
    for sf in shard_files:
        with safe_open(str(sf), framework="pt", device="cpu") as fh:
            for key in fh.keys():
                if model_type == "gpt2":
                    mapped = _remap_gpt2_tensor(
                        key, fh.get_tensor(key), tied=spec.tie_word_embeddings
                    )
                    if not mapped:
                        skipped.append(key)
                    else:
                        remapped.update(mapped)
                    continue

                mold_key = _map_hf_key_to_mold(key, tied=spec.tie_word_embeddings)
                if mold_key is None:
                    skipped.append(key)
                    continue
                tensor = fh.get_tensor(key)
                # Gemma RMSNorm uses (1 + weight); fold +1.0 into standard RMSNorm weight
                if model_type == "gemma" and (
                    mold_key == "final_norm.weight"
                    or mold_key.endswith((".norm1.weight", ".norm2.weight"))
                ):
                    tensor = (tensor.float() + 1.0).to(tensor.dtype)
                remapped[mold_key] = tensor

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights_path = out / "model.safetensors"
    save_file(remapped, str(weights_path))

    # Cross-check by instantiating `MoldLLM` and loading the remapped weights cleanly!
    model, model_py = instantiate_model_from_spec(spec)
    missing, unexpected = load_model(model, str(weights_path), strict=False)
    # Only lm_head.weight is allowed missing when tied (already shared with tok_emb.weight)
    real_missing = [k for k in missing if not (spec.tie_word_embeddings and k == "lm_head.weight")]
    if real_missing or unexpected:
        raise ValueError(
            f"Weight mapping mismatch! missing={real_missing}, unexpected={unexpected}"
        )

    spec.save_json(out / "config.json")
    (out / "model.py").write_text(model_py, encoding="utf-8")
    (out / "verify.py").write_text(generate_pytorch_project(spec).verify_py, encoding="utf-8")

    warnings: list[str] = []
    tok_src = src_path / "tokenizer.json"
    if tok_src.is_file():
        shutil.copy2(tok_src, out / "tokenizer.json")
    else:
        warnings.append(
            "tokenizer.json not found in HF source; convert or add a fast tokenizer.json "
            "before running Playground, Eval, or Post-training."
        )
    tok_cfg_src = src_path / "tokenizer_config.json"
    if tok_cfg_src.is_file():
        shutil.copy2(tok_cfg_src, out / "tokenizer_config.json")

    total_params = sum(p.numel() for p in model.parameters())
    state = {
        "step": 0,
        "tokens_seen": 0,
        "last_loss": 0.0,
        "architecture_name": spec.name,
        "source": "pretrained",
        "pretrained_uri": str(source_dir_or_repo),
    }
    (out / "train_state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    return PretrainedImportResult(
        model_type=model_type,
        architecture_name=spec.name,
        checkpoint_dir=str(out.resolve()),
        total_params=total_params,
        mapped_tensors=len(remapped),
        skipped_tensors=skipped,
        warnings=warnings,
    )
