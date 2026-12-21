"""Cross-verify Mold static analysis against real PyTorch instantiation & execution.

1. Zero-memory `torch.device("meta")` tests prove 0% parameter mismatch across ALL
   built-in presets and edge-case architecture variants.
2. Real CPU forward + backward + optimizer step + generation tests prove generated
   `model.py` trains cleanly with finite gradients.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import torch

from mold_core import ArchitectureSpec, analyze, generate_pytorch_project, get_preset, list_presets
from mold_core.ir import (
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


def _load_generated_module(spec: ArchitectureSpec, tmp_path: Path) -> ModuleType:
    generated = generate_pytorch_project(spec)
    out_dir = tmp_path / spec.name.replace("/", "_")
    generated.write(out_dir)

    mod_spec = importlib.util.spec_from_file_location(f"mold_gen_{spec.name}", out_dir / "model.py")
    assert mod_spec is not None and mod_spec.loader is not None
    module = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(module)
    return module


def _assert_meta_parity(spec: ArchitectureSpec, tmp_path: Path) -> None:
    report = analyze(spec)
    assert report.is_valid, f"Spec {spec.name} failed lint: {report.diagnostics}"

    module = _load_generated_module(spec, tmp_path)
    with torch.device("meta"):
        model = module.MoldLLM(module.MODEL_CONFIG)
        actual_params = sum(p.numel() for p in model.parameters())
        assert actual_params == report.parameters.total_params, (
            f"{spec.name}: analyzer={report.parameters.total_params:,} != pytorch={actual_params:,}"
        )

        seq = min(16, spec.max_seq_len)
        dummy = torch.zeros((2, seq), dtype=torch.long)
        logits, loss = model(dummy, targets=dummy)
        assert logits.shape == (2, seq, spec.vocab_size)
        assert loss is not None and loss.shape == ()


@pytest.mark.parametrize("preset", list_presets(), ids=lambda s: s.name)
def test_all_builtin_presets_zero_error_on_meta(preset: ArchitectureSpec, tmp_path: Path) -> None:
    _assert_meta_parity(preset, tmp_path)


def test_edge_case_variants_zero_error_on_meta(tmp_path: Path) -> None:
    variants = [
        # 1. Untied embeddings + ALiBi + Post-Norm + explicit head_dim != d_model//n_heads
        ArchitectureSpec(
            name="alibi-postnorm-untied",
            vocab_size=4096,
            max_seq_len=512,
            d_model=256,
            tie_word_embeddings=False,
            pos_encoding=PosEncodingConfig(type="alibi"),
            final_norm=NormConfig(type="layer_norm", bias=False),
            stages=[
                BlockStage(
                    repeat=3,
                    blocks=[
                        BlockSpec(
                            norm_position="post",
                            norm=NormConfig(type="layer_norm", bias=False),
                            mixer=AttentionMixer(
                                n_heads=6, n_kv_heads=2, head_dim=64, bias=True, qk_norm=False
                            ),
                            ffn=DenseFfn(activation="geglu", intermediate_size=640, bias=True),
                        )
                    ],
                )
            ],
        ),
        # 2. 7B-scale model verified instantaneously on meta device with 0 bytes RAM!
        ArchitectureSpec(
            name="llama-7b-meta",
            vocab_size=128256,
            max_seq_len=8192,
            d_model=4096,
            tie_word_embeddings=False,
            pos_encoding=PosEncodingConfig(type="rope", rope_theta=500000.0, yarn_scale=2.0),
            final_norm=NormConfig(type="rms_norm"),
            stages=[
                BlockStage(
                    repeat=32,
                    blocks=[
                        BlockSpec(
                            norm=NormConfig(type="rms_norm"),
                            mixer=AttentionMixer(n_heads=32, n_kv_heads=8, head_dim=128),
                            ffn=DenseFfn(activation="swiglu", intermediate_size=14336),
                        )
                    ],
                )
            ],
        ),
        # 3. MLA without Q compression (q_lora_rank=None) and asymmetric v_head_dim != qk_head_dim
        ArchitectureSpec(
            name="mla-no-qlora-asym",
            vocab_size=4096,
            max_seq_len=1024,
            d_model=256,
            tie_word_embeddings=True,
            pos_encoding=PosEncodingConfig(type="rope"),
            final_norm=NormConfig(type="rms_norm"),
            stages=[
                BlockStage(
                    repeat=2,
                    blocks=[
                        BlockSpec(
                            norm=NormConfig(type="rms_norm"),
                            mixer=MlaMixer(
                                n_heads=4,
                                kv_lora_rank=64,
                                q_lora_rank=None,
                                qk_nope_head_dim=32,
                                qk_rope_head_dim=16,
                                v_head_dim=64,
                                bias=True,
                            ),
                            ffn=DenseFfn(activation="swiglu", intermediate_size=512),
                        )
                    ],
                )
            ],
        ),
    ]
    for spec in variants:
        _assert_meta_parity(spec, tmp_path)


def test_codegen_rejects_invalid_architecture() -> None:
    bad = get_preset("llama-150m")
    mixer = bad.stages[0].blocks[0].mixer
    assert isinstance(mixer, AttentionMixer)
    mixer.n_kv_heads = 5  # invalid GQA
    with pytest.raises(ValueError, match="E002"):
        generate_pytorch_project(bad)


def test_real_forward_backward_and_generate_hybrid_moe(tmp_path: Path) -> None:
    """Run an actual training step + generation on CPU with Attention + SSM + MoE combined."""
    spec = ArchitectureSpec(
        name="tiny-kitchen-sink",
        vocab_size=256,
        max_seq_len=32,
        d_model=64,
        tie_word_embeddings=True,
        pos_encoding=PosEncodingConfig(type="rope"),
        final_norm=NormConfig(type="rms_norm"),
        stages=[
            BlockStage(
                repeat=1,
                blocks=[
                    BlockSpec(
                        name="attn_moe",
                        mixer=AttentionMixer(
                            n_heads=4, n_kv_heads=2, head_dim=16, qk_norm=True, sliding_window=8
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
                        ffn=DenseFfn(activation="relu", intermediate_size=128),
                    ),
                    BlockSpec(
                        name="mla_dense",
                        mixer=MlaMixer(
                            n_heads=4,
                            kv_lora_rank=32,
                            q_lora_rank=48,
                            qk_nope_head_dim=12,
                            qk_rope_head_dim=4,
                            v_head_dim=16,
                        ),
                        ffn=DenseFfn(activation="swiglu", intermediate_size=128),
                    ),
                ],
            )
        ],
    )

    rep = analyze(spec)
    module = _load_generated_module(spec, tmp_path)
    model = module.MoldLLM(module.MODEL_CONFIG)
    assert sum(p.numel() for p in model.parameters()) == rep.parameters.total_params

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randint(0, spec.vocab_size, (2, 12))
    y = torch.randint(0, spec.vocab_size, (2, 12))

    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 12, spec.vocab_size)
    assert loss is not None and torch.isfinite(loss)

    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(torch.isfinite(torch.tensor(g)) for g in grad_norms)
    opt.step()

    out_ids = model.generate(x[:1, :4], max_new_tokens=5, temperature=0.8, top_k=10)
    assert out_ids.shape == (1, 9)
