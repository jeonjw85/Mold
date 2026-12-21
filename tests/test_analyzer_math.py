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


def test_deepseek_mla_compresses_kv_cache_and_populates_context_sweep() -> None:
    gqa_moe = analyze(get_preset("moe-300m"), TrainingSimConfig(seq_len=4096))
    mla_moe = analyze(get_preset("deepseek-mla-300m"), TrainingSimConfig(seq_len=4096))

    # GQA 4 KV heads * 64 * 2 = 512 dims/layer vs MLA 128 + 16 = 144 dims/layer (>3.5x smaller!)
    assert mla_moe.parameters.mla > 0
    assert mla_moe.memory.kv_cache_bytes_per_token * 3 < gqa_moe.memory.kv_cache_bytes_per_token
    assert len(mla_moe.context_sweep) == 7
    assert mla_moe.context_sweep[0].seq_len == 512
    assert mla_moe.context_sweep[-1].seq_len == 32768
    assert (
        mla_moe.context_sweep[-1].attention_quad_share_pct
        > mla_moe.context_sweep[0].attention_quad_share_pct
    )


def test_non_embedding_params_tying_invariance_and_hardware_validation() -> None:
    import pytest
    from pydantic import ValidationError

    tied = get_preset("llama-150m").model_copy(update={"tie_word_embeddings": True})
    untied = get_preset("llama-150m").model_copy(update={"tie_word_embeddings": False})
    r_tied = analyze(tied)
    r_untied = analyze(untied)
    assert r_tied.parameters.non_embedding_params == r_untied.parameters.non_embedding_params
    assert r_tied.scaling.chinchilla_optimal_tokens == r_untied.scaling.chinchilla_optimal_tokens

    with pytest.raises(ValidationError, match="Unknown hardware profile"):
        TrainingSimConfig(hardware_ids=["nonexistent-gpu"])
