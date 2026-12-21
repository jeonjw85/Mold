"""End-to-end verification tests for `mold-runtime`:
- BPE Tokenizer training & multilingual fertility/compression analysis
- Memmap uint16 binary sharding
- WSD & Cosine LR scheduling math
- Real From-Scratch pretraining on Apple MPS (when available) & CPU, loss decrease,
  checkpoint save + resume, Safetensors & GGUF v3 binary export + header parsing
- Interactive generation playground with per-token logprobs, entropy, and Top-K candidates
"""

from __future__ import annotations

import threading
from pathlib import Path

import torch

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
)
from mold_runtime import (
    PretrainRunConfig,
    build_memmap_shards,
    compute_lr,
    export_gguf,
    export_safetensors_bundle,
    generate_with_logprobs,
    get_sample_corpus,
    inspect_gguf_header,
    inspect_tokenization,
    list_checkpoints,
    run_e2e_build,
    run_pretrain,
    train_bpe_tokenizer,
)


def _tiny_spec(use_mla_moe: bool = False) -> ArchitectureSpec:
    if use_mla_moe:
        block = BlockSpec(
            name="tiny_mla_moe",
            norm=NormConfig(type="rms_norm"),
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
        )
    else:
        block = BlockSpec(
            name="tiny_gqa",
            norm=NormConfig(type="rms_norm"),
            mixer=AttentionMixer(n_heads=4, n_kv_heads=2, head_dim=16, qk_norm=True),
            ffn=DenseFfn(activation="swiglu", intermediate_size=128),
        )

    return ArchitectureSpec(
        name="tiny-test-llm",
        vocab_size=512,
        max_seq_len=64,
        d_model=64,
        tie_word_embeddings=True,
        pos_encoding=PosEncodingConfig(type="rope"),
        final_norm=NormConfig(type="rms_norm"),
        stages=[BlockStage(name="blocks", repeat=2, blocks=[block])],
    )


def test_bpe_tokenizer_and_fertility_inspection(tmp_path: Path) -> None:
    corpus = get_sample_corpus(repeat=10)
    tok, manifest = train_bpe_tokenizer(corpus, tmp_path / "tok", vocab_size=512)
    assert manifest.actual_vocab_size <= 512
    assert manifest.actual_vocab_size >= 260
    assert Path(manifest.tokenizer_path).is_file()

    ko_insp = inspect_tokenization(tok, "생성형 언어 모델은 다음 토큰을 예측한다.")
    en_insp = inspect_tokenization(tok, "Transformers process token sequences in parallel.")
    assert ko_insp.token_count > 0 and ko_insp.bytes_per_token > 1.0
    assert en_insp.token_count > 0 and en_insp.fertility > 0.0
    assert "".join(p.text for p in en_insp.pieces) == en_insp.text


def test_lr_schedules_warmup_cosine_and_wsd() -> None:
    # Warmup climbs linearly
    assert abs(compute_lr(5, 100, 1e-3, 0.1, 10, "wsd") - 5e-4) < 1e-9
    # WSD stays flat in stable phase (step 50 of 100, decay starts at 82)
    assert abs(compute_lr(50, 100, 1e-3, 0.1, 10, "wsd", decay_ratio=0.2) - 1e-3) < 1e-9
    # WSD decays to min_lr at final step
    assert abs(compute_lr(100, 100, 1e-3, 0.1, 10, "wsd", decay_ratio=0.2) - 1e-4) < 1e-9
    # Cosine decays smoothly to min_lr
    assert abs(compute_lr(100, 100, 1e-3, 0.1, 10, "cosine") - 1e-4) < 1e-9


def test_e2e_build_export_gguf_and_logprob_playground(tmp_path: Path) -> None:
    """Full pipeline: Tokenizer -> Shards -> Pretrain -> Safetensors + GGUF -> Playground."""
    spec = _tiny_spec(use_mla_moe=True)
    result = run_e2e_build(
        spec=spec,
        work_dir=tmp_path / "build",
        vocab_size=512,
        train_config=PretrainRunConfig(
            run_name="e2e-mla-moe",
            max_steps=15,
            seq_len=32,
            micro_batch_size=4,
            lr=3e-3,
            warmup_steps=3,
            eval_interval=5,
            eval_batches=2,
            checkpoint_interval=10,
            sample_tokens=8,
        ),
        export_gguf_dtype="f16",
    )

    # Loss should drop cleanly on the repeating corpus
    first_loss = result.training.metrics[0].train_loss
    final_loss = result.training.final_train_loss
    assert result.training.steps_completed == 15
    assert final_loss < first_loss, f"Expected loss drop: {first_loss} -> {final_loss}"

    # Verify both Safetensors and GGUF v3 binary exports
    assert len(result.exports) == 2
    gguf_art = next(e for e in result.exports if e.format == "gguf_f16")
    header = inspect_gguf_header(gguf_art.output_path)
    assert header["version"] == 3
    assert header["tensor_count"] == gguf_art.tensor_count
    assert header["metadata"]["general.architecture"] == "mold"
    assert header["metadata"]["mold.vocab_size"] == 512

    # Verify Safetensors bundle re-export + checkpoint discovery
    reexport = export_safetensors_bundle(result.training.checkpoint_dir, tmp_path / "reexport")
    assert reexport.tensor_count > 0
    gguf_f32 = export_gguf(result.training.checkpoint_dir, tmp_path / "out.gguf", dtype="f32")
    assert inspect_gguf_header(gguf_f32.output_path)["version"] == 3
    assert len(list_checkpoints(tmp_path / "build")) >= 1

    # Verify interactive logprob & entropy playground
    gen = generate_with_logprobs(
        result.training.checkpoint_dir,
        prompt="Transformers ",
        max_new_tokens=10,
        temperature=0.8,
        top_k=10,
        seed=7,
    )
    assert 1 <= len(gen.tokens) <= 10
    for tok in gen.tokens:
        assert 0.0 < tok.prob <= 1.0
        assert tok.logprob <= 0.0
        assert tok.entropy >= 0.0
        assert len(tok.top_candidates) == 5


def test_pretrain_resume_and_cooperative_stop(tmp_path: Path) -> None:
    spec = _tiny_spec(use_mla_moe=False)
    corpus = get_sample_corpus(repeat=15)
    tok, _ = train_bpe_tokenizer(corpus, tmp_path / "tok", vocab_size=512)
    build_memmap_shards(corpus, tok, tmp_path / "shards")

    # Cooperative stop after 3 steps
    stop_ev = threading.Event()

    def _on_step(ev) -> None:
        if ev.step >= 3:
            stop_ev.set()

    part1 = run_pretrain(
        spec=spec,
        shard_dir=tmp_path / "shards",
        tokenizer_path_or_dir=tmp_path / "tok",
        config=PretrainRunConfig(
            output_dir=str(tmp_path / "run"),
            device="cpu",
            max_steps=10,
            seq_len=32,
            micro_batch_size=2,
            eval_interval=5,
            sample_tokens=0,
        ),
        on_step=_on_step,
        stop_event=stop_ev,
    )
    assert part1.stopped_early is True
    assert part1.steps_completed == 3

    # Resume cleanly to step 6
    part2 = run_pretrain(
        spec=spec,
        shard_dir=tmp_path / "shards",
        tokenizer_path_or_dir=tmp_path / "tok",
        config=PretrainRunConfig(
            output_dir=str(tmp_path / "run"),
            device="cpu",
            max_steps=6,
            seq_len=32,
            micro_batch_size=2,
            eval_interval=3,
            sample_tokens=0,
        ),
        resume_from=part1.checkpoint_dir,
    )
    assert part2.stopped_early is False
    assert part2.steps_completed == 6
    assert part2.tokens_seen > part1.tokens_seen


def test_mps_auto_device_runs_when_available(tmp_path: Path) -> None:
    if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        return
    spec = _tiny_spec(use_mla_moe=False)
    res = run_e2e_build(
        spec=spec,
        work_dir=tmp_path / "mps_build",
        vocab_size=512,
        train_config=PretrainRunConfig(
            device="mps",
            max_steps=5,
            seq_len=32,
            micro_batch_size=4,
            eval_interval=5,
            sample_tokens=4,
        ),
    )
    assert res.training.device == "mps"
    assert res.training.steps_completed == 5
