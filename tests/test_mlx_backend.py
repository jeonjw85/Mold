"""Verification tests for the native Apple Silicon MLX backend (`backend: mlx_local`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from mold_core import analyze
from mold_core.ir import (
    ArchitectureSpec,
    AttentionMixer,
    BlockSpec,
    BlockStage,
    DenseFfn,
    MlaMixer,
    MoEFfn,
    NormConfig,
    PosEncodingConfig,
    SsmMixer,
)
from mold_runtime import (
    PretrainRunConfig,
    build_mlx_model,
    count_mlx_params,
    generate_with_logprobs,
    inspect_gguf_header,
    mlx_available,
    run_e2e_build,
)

pytestmark = pytest.mark.skipif(not mlx_available(), reason="Apple MLX only runs on Apple Silicon")


def _mlx_kitchen_sink_spec() -> ArchitectureSpec:
    return ArchitectureSpec(
        name="mlx-kitchen-sink",
        vocab_size=512,
        max_seq_len=64,
        d_model=64,
        tie_word_embeddings=True,
        pos_encoding=PosEncodingConfig(type="rope"),
        final_norm=NormConfig(type="rms_norm"),
        stages=[
            BlockStage(
                name="mixed",
                repeat=1,
                blocks=[
                    BlockSpec(
                        name="gqa_dense",
                        mixer=AttentionMixer(n_heads=4, n_kv_heads=2, head_dim=16, qk_norm=True),
                        ffn=DenseFfn(activation="swiglu", intermediate_size=128),
                    ),
                    BlockSpec(
                        name="mla_moe",
                        mixer=MlaMixer(
                            n_heads=4,
                            kv_lora_rank=32,
                            q_lora_rank=48,
                            qk_nope_head_dim=12,
                            qk_rope_head_dim=4,
                            v_head_dim=16,
                        ),
                        ffn=MoEFfn(
                            activation="swiglu",
                            intermediate_size=64,
                            num_experts=4,
                            top_k=2,
                            num_shared_experts=1,
                        ),
                    ),
                    BlockSpec(
                        name="ssm_dense",
                        mixer=SsmMixer(expand=2, d_state=8, d_conv=4),
                        ffn=DenseFfn(activation="gelu", intermediate_size=128),
                    ),
                ],
            )
        ],
    )


def test_mlx_exact_zero_error_parameter_parity() -> None:
    spec = _mlx_kitchen_sink_spec()
    expected = analyze(spec).parameters.total_params
    model = build_mlx_model(spec)
    actual = count_mlx_params(model)
    assert actual == expected, f"MLX param mismatch: expected={expected:,}, actual={actual:,}"


def test_mlx_e2e_pretrain_cross_loads_into_pytorch_playground_and_gguf(tmp_path: Path) -> None:
    spec = _mlx_kitchen_sink_spec()
    res = run_e2e_build(
        spec=spec,
        work_dir=tmp_path / "mlx_build",
        vocab_size=512,
        backend="mlx_local",
        train_config=PretrainRunConfig(
            run_name="mlx-test",
            max_steps=15,
            seq_len=32,
            micro_batch_size=4,
            lr=3e-3,
            warmup_steps=3,
            eval_interval=5,
            eval_batches=2,
            sample_tokens=8,
        ),
        export_gguf_dtype="f16",
    )

    assert res.training.device == "mlx-metal"
    assert res.training.steps_completed == 15
    assert res.training.final_train_loss < res.training.metrics[0].train_loss

    # Cross-framework check: MLX-saved model.safetensors loads seamlessly into PyTorch Playground!
    gen = generate_with_logprobs(
        res.training.checkpoint_dir,
        prompt="Transformers ",
        max_new_tokens=8,
        temperature=0.8,
        device_pref="cpu",
        seed=42,
    )
    assert len(gen.tokens) >= 1

    gguf_art = next(e for e in res.exports if e.format == "gguf_f16")
    assert inspect_gguf_header(gguf_art.output_path)["version"] == 3


def test_mlx_init_matches_spec_and_residual_scaling() -> None:
    import math

    import mlx.core as mx

    mx.random.seed(123)
    spec = ArchitectureSpec(
        name="mlx-init-test",
        vocab_size=512,
        max_seq_len=64,
        d_model=128,
        stages=[
            BlockStage(
                name="s",
                repeat=4,
                blocks=[
                    BlockSpec(
                        name="b",
                        mixer=AttentionMixer(n_heads=4, n_kv_heads=2, head_dim=32),
                        ffn=DenseFfn(activation="swiglu", intermediate_size=256),
                    )
                ],
            )
        ],
    )
    model = build_mlx_model(spec)
    mx.eval(model.parameters())

    base_std = spec.init.std
    resid_std = base_std / math.sqrt(2.0 * len(model.blocks))
    tok_std = float(mx.std(model.tok_emb.weight).item())
    q_std = float(mx.std(model.blocks[0].mixer.q_proj.weight).item())
    o_std = float(mx.std(model.blocks[0].mixer.o_proj.weight).item())
    down_std = float(mx.std(model.blocks[0].ffn.down_proj.weight).item())

    assert abs(tok_std - base_std) < 0.004, f"tok_emb std={tok_std}, expected ~{base_std}"
    assert abs(q_std - base_std) < 0.004, f"q_proj std={q_std}, expected ~{base_std}"
    assert abs(o_std - resid_std) < 0.002, f"o_proj std={o_std}, expected ~{resid_std}"
    assert abs(down_std - resid_std) < 0.002, f"down_proj std={down_std}, expected ~{resid_std}"
