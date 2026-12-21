"""Built-in reference LLM architecture presets."""

from __future__ import annotations

from mold_core.ir.architecture import (
    ArchitectureSpec,
    AttentionMixer,
    BlockSpec,
    BlockStage,
    DenseFfn,
    InitConfig,
    MlaMixer,
    MoEFfn,
    NormConfig,
    PosEncodingConfig,
    SsmMixer,
)


def _gpt2_124m() -> ArchitectureSpec:
    """Classic GPT-2 Small (124,439,808 params): faithful baseline with unpadded 50,257 vocab."""
    return ArchitectureSpec(
        name="gpt2-124m",
        description="Classic GPT-2 Small baseline (MHA, LayerNorm, GELU, Learned Abs PosEnc)",
        vocab_size=50257,
        max_seq_len=1024,
        d_model=768,
        tie_word_embeddings=True,
        emb_dropout=0.0,
        pos_encoding=PosEncodingConfig(type="learned_abs"),
        final_norm=NormConfig(type="layer_norm", eps=1e-5, bias=True),
        init=InitConfig(std=0.02, residual_scaling="gpt2"),
        stages=[
            BlockStage(
                name="gpt2_blocks",
                repeat=12,
                blocks=[
                    BlockSpec(
                        name="decoder",
                        norm_position="pre",
                        norm=NormConfig(type="layer_norm", eps=1e-5, bias=True),
                        mixer=AttentionMixer(n_heads=12, n_kv_heads=12, bias=True),
                        ffn=DenseFfn(activation="gelu", intermediate_size=3072, bias=True),
                    )
                ],
            )
        ],
    )


def _llama_150m() -> ArchitectureSpec:
    """Modern Llama-3 / Qwen3 style dense 150M model: ideal Apple Silicon from-scratch starter."""
    return ArchitectureSpec(
        name="llama-150m",
        description="Modern dense LLM (GQA, RoPE, RMSNorm, QK-Norm, SwiGLU) for local pretraining",
        vocab_size=32768,
        max_seq_len=2048,
        d_model=768,
        tie_word_embeddings=True,
        pos_encoding=PosEncodingConfig(type="rope", rope_theta=500000.0),
        final_norm=NormConfig(type="rms_norm", eps=1e-6),
        init=InitConfig(std=0.02, residual_scaling="gpt2"),
        stages=[
            BlockStage(
                name="llama_blocks",
                repeat=20,
                blocks=[
                    BlockSpec(
                        name="decoder",
                        norm_position="pre",
                        norm=NormConfig(type="rms_norm", eps=1e-6),
                        mixer=AttentionMixer(
                            n_heads=12, n_kv_heads=4, head_dim=64, bias=False, qk_norm=True
                        ),
                        ffn=DenseFfn(activation="swiglu", intermediate_size=2048, bias=False),
                    )
                ],
            )
        ],
    )


def _moe_300m() -> ArchitectureSpec:
    """DeepSeek-style Sparse MoE (~299M total / ~129M active) with shared + routed experts."""
    return ArchitectureSpec(
        name="moe-300m",
        description="DeepSeek-style Sparse MoE (8 routed top-2 + 1 shared expert, GQA, RoPE)",
        vocab_size=32768,
        max_seq_len=2048,
        d_model=768,
        tie_word_embeddings=True,
        pos_encoding=PosEncodingConfig(type="rope", rope_theta=100000.0),
        final_norm=NormConfig(type="rms_norm", eps=1e-6),
        init=InitConfig(std=0.02, residual_scaling="gpt2"),
        stages=[
            BlockStage(
                name="moe_blocks",
                repeat=12,
                blocks=[
                    BlockSpec(
                        name="moe_decoder",
                        norm_position="pre",
                        norm=NormConfig(type="rms_norm", eps=1e-6),
                        mixer=AttentionMixer(
                            n_heads=12, n_kv_heads=4, head_dim=64, bias=False, qk_norm=True
                        ),
                        ffn=MoEFfn(
                            activation="swiglu",
                            intermediate_size=1024,
                            num_experts=8,
                            top_k=2,
                            num_shared_experts=1,
                            shared_intermediate_size=1024,
                            bias=False,
                        ),
                    )
                ],
            )
        ],
    )


def _hybrid_150m() -> ArchitectureSpec:
    """Jamba-style Hybrid (3 SSM + 1 Attention x 4 = 16 layers, ~152M) with tiny KV cache."""
    ssm_block = BlockSpec(
        name="ssm_block",
        norm_position="pre",
        norm=NormConfig(type="rms_norm", eps=1e-6),
        mixer=SsmMixer(expand=2, d_state=16, d_conv=4, bias=False),
        ffn=DenseFfn(activation="swiglu", intermediate_size=2048, bias=False),
    )
    attn_block = BlockSpec(
        name="attn_block",
        norm_position="pre",
        norm=NormConfig(type="rms_norm", eps=1e-6),
        mixer=AttentionMixer(
            n_heads=12,
            n_kv_heads=4,
            head_dim=64,
            bias=False,
            qk_norm=True,
            sliding_window=1024,
        ),
        ffn=DenseFfn(activation="swiglu", intermediate_size=2048, bias=False),
    )
    return ArchitectureSpec(
        name="hybrid-150m",
        description="Hybrid 3:1 SSM+Attention architecture with 4x smaller KV cache",
        vocab_size=32768,
        max_seq_len=4096,
        d_model=768,
        tie_word_embeddings=True,
        pos_encoding=PosEncodingConfig(type="rope", rope_theta=500000.0),
        final_norm=NormConfig(type="rms_norm", eps=1e-6),
        init=InitConfig(std=0.02, residual_scaling="gpt2"),
        stages=[
            BlockStage(
                name="hybrid_cycle",
                repeat=4,
                blocks=[ssm_block, ssm_block, ssm_block, attn_block],
            )
        ],
    )


def _deepseek_mla_300m() -> ArchitectureSpec:
    """DeepSeek-V3 style MLA + Sparse MoE (~295M total / ~125M active, ultra-low KV cache)."""
    return ArchitectureSpec(
        name="deepseek-mla-300m",
        description="DeepSeek-V3 style MLA (compressed KV) + Sparse MoE (8x top-2 + 1 shared)",
        vocab_size=32768,
        max_seq_len=4096,
        d_model=768,
        tie_word_embeddings=True,
        pos_encoding=PosEncodingConfig(type="rope", rope_theta=100000.0),
        final_norm=NormConfig(type="rms_norm", eps=1e-6),
        init=InitConfig(std=0.02, residual_scaling="gpt2"),
        stages=[
            BlockStage(
                name="deepseek_blocks",
                repeat=12,
                blocks=[
                    BlockSpec(
                        name="mla_moe_decoder",
                        norm_position="pre",
                        norm=NormConfig(type="rms_norm", eps=1e-6),
                        mixer=MlaMixer(
                            n_heads=12,
                            kv_lora_rank=128,
                            q_lora_rank=256,
                            qk_nope_head_dim=48,
                            qk_rope_head_dim=16,
                            v_head_dim=64,
                            bias=False,
                        ),
                        ffn=MoEFfn(
                            activation="swiglu",
                            intermediate_size=1024,
                            num_experts=8,
                            top_k=2,
                            num_shared_experts=1,
                            shared_intermediate_size=1024,
                            bias=False,
                        ),
                    )
                ],
            )
        ],
    )


def _blank() -> ArchitectureSpec:
    """Minimal 1-layer starter skeleton for building an architecture from scratch."""
    return ArchitectureSpec(
        name="blank",
        description=(
            "Blank starter skeleton (1L decoder): configure dimensions and blocks from scratch"
        ),
        vocab_size=32768,
        max_seq_len=1024,
        d_model=256,
        tie_word_embeddings=True,
        pos_encoding=PosEncodingConfig(type="rope", rope_theta=10000.0),
        final_norm=NormConfig(type="rms_norm", eps=1e-6),
        init=InitConfig(std=0.02, residual_scaling="gpt2"),
        stages=[
            BlockStage(
                name="blocks",
                repeat=1,
                blocks=[
                    BlockSpec(
                        name="decoder",
                        norm_position="pre",
                        norm=NormConfig(type="rms_norm", eps=1e-6),
                        mixer=AttentionMixer(
                            n_heads=4, n_kv_heads=2, head_dim=64, bias=False, qk_norm=True
                        ),
                        ffn=DenseFfn(activation="swiglu", intermediate_size=704, bias=False),
                    )
                ],
            )
        ],
    )


PRESETS: dict[str, ArchitectureSpec] = {
    "blank": _blank(),
    "gpt2-124m": _gpt2_124m(),
    "llama-150m": _llama_150m(),
    "deepseek-mla-300m": _deepseek_mla_300m(),
    "moe-300m": _moe_300m(),
    "hybrid-150m": _hybrid_150m(),
}


def list_presets() -> list[ArchitectureSpec]:
    return [spec.model_copy(deep=True) for spec in PRESETS.values()]


def get_preset(name: str) -> ArchitectureSpec:
    if name not in PRESETS:
        available = ", ".join(PRESETS)
        raise KeyError(f"Unknown preset '{name}'. Available: {available}")
    return PRESETS[name].model_copy(deep=True)
