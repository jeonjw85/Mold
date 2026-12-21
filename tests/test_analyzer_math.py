from __future__ import annotations

from mold_core import ParallelismConfig, TrainingSimConfig, analyze, get_preset


def test_gpt2_small_exact_openai_parameter_count() -> None:
    """OpenAI GPT-2 Small (12L, d=768, vocab=50257, tied) has exactly 124,439,808 params."""
    rep = analyze(get_preset("gpt2-124m"))
    assert rep.parameters.total_params == 124_439_808
    assert rep.parameters.active_params == 124_439_808


def test_moe_active_params_strictly_less_than_total() -> None:
    rep = analyze(get_preset("moe-300m"))
    assert rep.parameters.active_params < rep.parameters.total_params
    # 8 routed experts, top_k=2 -> active routed is 1/4 of total routed
    assert rep.parameters.ffn_moe_routed_active * 4 == rep.parameters.ffn_moe_routed_total


def test_long_context_increases_attention_quad_flops_and_6n_ratio() -> None:
    spec = get_preset("llama-150m")
    short_rep = analyze(spec, TrainingSimConfig(seq_len=512))
    long_rep = analyze(spec, TrainingSimConfig(seq_len=16384))
    assert long_rep.flops.attention_quad_fwd_flops_per_token > (
        short_rep.flops.attention_quad_fwd_flops_per_token * 20
    )
    assert long_rep.flops.exact_to_6n_ratio > short_rep.flops.exact_to_6n_ratio


def test_hybrid_ssm_has_much_smaller_kv_cache_than_dense_attention() -> None:
    dense = analyze(get_preset("llama-150m"), TrainingSimConfig(seq_len=4096))
    hybrid = analyze(get_preset("hybrid-150m"), TrainingSimConfig(seq_len=4096))
    # Hybrid has 4 attention layers with sliding window 1024 vs 16 full attention layers
    assert hybrid.memory.kv_cache_bytes_at_seq_len < dense.memory.kv_cache_bytes_at_seq_len // 8
    assert hybrid.memory.ssm_state_bytes > 0


def test_zero3_and_full_checkpointing_reduce_per_device_vram() -> None:
    spec = get_preset("llama-150m")
    base = analyze(
        spec,
        TrainingSimConfig(
            micro_batch_size=4,
            activation_checkpointing="none",
            flash_attention=False,
        ),
    )
    ckpt = analyze(
        spec,
        TrainingSimConfig(
            micro_batch_size=4,
            activation_checkpointing="full",
            flash_attention=True,
        ),
    )
    fsdp = analyze(
        spec,
        TrainingSimConfig(
            micro_batch_size=4,
            activation_checkpointing="full",
            flash_attention=True,
            parallelism=ParallelismConfig(dp=4, zero_stage=3),
        ),
    )
    assert ckpt.memory.activations_bytes < base.memory.activations_bytes
    assert fsdp.memory.weights_bytes == ckpt.memory.weights_bytes // 4
    assert fsdp.memory.optimizer_bytes == ckpt.memory.optimizer_bytes // 4
    assert fsdp.memory.total_training_bytes < ckpt.memory.total_training_bytes
