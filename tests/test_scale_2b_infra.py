"""Tests for 2B+ scale-up infrastructure:
- Constant-RAM streaming multi-shard token builder & O(log S) memmap dataset
- Generated PyTorch activation checkpointing gradient parity (Dense & MoE)
- Real 2-process `torchrun` DDP & FSDP2 distributed training + checkpoint export
- BF16 + gradient accumulation + activation checkpointing post-training (SFT/DPO/GRPO)
- Apple Silicon MLX BF16 pretraining, `mx.checkpoint`, and native MLX LoRA SFT
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from mold_core.ir import (
    ArchitectureSpec,
    AttentionMixer,
    BlockSpec,
    BlockStage,
    DenseFfn,
    MoEFfn,
    NormConfig,
    PosEncodingConfig,
)
from mold_runtime import (
    DEFAULT_MOLD_CHAT_TEMPLATE,
    LoraConfig,
    MemmapTokenDataset,
    PretrainRunConfig,
    build_memmap_shards,
    export_gguf,
    generate_with_logprobs,
    get_sample_corpus,
    inspect_gguf_header,
    instantiate_model_from_spec,
    load_lora_adapter,
    mlx_available,
    run_dpo,
    run_e2e_build,
    run_grpo,
    run_mlx_pretrain,
    run_mlx_sft,
    run_sft,
    train_bpe_tokenizer,
)


def _tiny_llama_spec(name: str = "scale-test", moe: bool = False) -> ArchitectureSpec:
    ffn = (
        MoEFfn(activation="swiglu", intermediate_size=64, num_experts=4, top_k=2)
        if moe
        else DenseFfn(activation="swiglu", intermediate_size=128)
    )
    return ArchitectureSpec(
        name=name,
        vocab_size=512,
        max_seq_len=64,
        d_model=64,
        pos_encoding=PosEncodingConfig(type="rope", rope_style="neox"),
        final_norm=NormConfig(type="rms_norm"),
        stages=[
            BlockStage(
                repeat=2,
                blocks=[
                    BlockSpec(
                        mixer=AttentionMixer(n_heads=4, n_kv_heads=2, head_dim=16, qk_norm=False),
                        ffn=ffn,
                    )
                ],
            )
        ],
    )


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_streaming_multi_shard_builder_and_loader(tmp_path: Path) -> None:
    corpus = get_sample_corpus(repeat=12)
    tok, _ = train_bpe_tokenizer(corpus, tmp_path / "tok", vocab_size=512)

    # Small shard_size_tokens forces rollover across multiple numbered `.bin` shards
    manifest = build_memmap_shards(
        corpus, tok, tmp_path / "shards", val_ratio=0.15, shard_size_tokens=250
    )
    train_shards = manifest.resolved_train_shards()
    val_shards = manifest.resolved_val_shards()
    assert len(train_shards) >= 5
    assert len(val_shards) >= 2
    assert manifest.train_tokens + manifest.val_tokens == manifest.total_tokens
    assert all(Path(p).is_file() for p in train_shards + val_shards)

    ds = MemmapTokenDataset.from_manifest(manifest, "train", seq_len=32)
    assert len(ds) > 500
    # Index across first, middle, and final shards cleanly
    for idx in (0, len(ds) // 2, len(ds) - 1):
        x, y = ds[idx]
        assert x.shape == (32,) and y.shape == (32,)
        assert torch.equal(x[1:], y[:-1])

    xs, ys = ds.sample_numpy_batch(np.random.default_rng(7), batch_size=8, dtype=np.int32)
    assert xs.shape == (8, 32) and ys.shape == (8, 32)

    # Single-document edge case still produces non-empty train and val splits
    single = build_memmap_shards(
        ["Transformers predict the next token accurately across long contexts." * 4],
        tok,
        tmp_path / "single_shard",
        val_ratio=0.2,
    )
    assert single.train_tokens >= 2 and single.val_tokens >= 2


@pytest.mark.parametrize("moe", [False, True])
def test_codegen_activation_checkpointing_exact_grad_parity(moe: bool) -> None:
    spec = _tiny_llama_spec(name="ckpt-parity", moe=moe)
    torch.manual_seed(42)
    m_ref, _ = instantiate_model_from_spec(spec)
    torch.manual_seed(42)
    m_ckpt, _ = instantiate_model_from_spec(spec)
    m_ckpt.enable_gradient_checkpointing(True)  # type: ignore[operator]

    x = torch.randint(0, spec.vocab_size, (2, 16))
    y = torch.randint(0, spec.vocab_size, (2, 16))

    _, loss_ref = m_ref(x, targets=y)
    loss_ref.backward()
    _, loss_ckpt = m_ckpt(x, targets=y)
    loss_ckpt.backward()

    assert abs(float(loss_ref.item()) - float(loss_ckpt.item())) < 1e-6
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_ckpt.named_parameters(), strict=True):
        assert n1 == n2
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"Grad mismatch in {n1}"


def test_real_multiprocess_torchrun_ddp_and_fsdp2(tmp_path: Path) -> None:
    spec = _tiny_llama_spec(name="dist-scale")
    arch_path = spec.save_json(tmp_path / "arch.json")
    corpus = get_sample_corpus(repeat=15)
    tok, _ = train_bpe_tokenizer(corpus, tmp_path / "tok", vocab_size=512)
    build_memmap_shards(corpus, tok, tmp_path / "shards", shard_size_tokens=300)

    env = dict(os.environ)
    if sys.platform == "darwin":
        env.setdefault("GLOO_SOCKET_IFNAME", "lo0")

    losses: dict[str, float] = {}
    for strat in ("ddp", "fsdp"):
        out_dir = tmp_path / f"run_{strat}"
        port = _free_local_port()
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--master_addr=127.0.0.1",
            f"--master_port={port}",
            "--nproc_per_node=2",
            "-m",
            "mold_cli.main",
            "train",
            str(arch_path),
            "--shards",
            str(tmp_path / "shards"),
            "--tokenizer",
            str(tmp_path / "tok"),
            "--out",
            str(out_dir),
            "--steps",
            "4",
            "--seq-len",
            "32",
            "--batch-size",
            "2",
            "--grad-accum",
            "2",
            "--ckpt",
            "full",
            "--distributed",
            strat,
            "--device",
            "cpu",
        ]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, f"{strat} failed:\n{proc.stdout}\n{proc.stderr}"

        result_json = (out_dir / "result.json").read_text(encoding="utf-8")
        assert f'"distributed_strategy": "{strat}"' in result_json
        assert '"world_size": 2' in result_json
        # 2 ranks * 2 micro_batch * 32 seq * 2 grad_accum * 4 steps = 1024 tokens
        assert '"tokens_seen": 1024' in result_json

        ckpt = out_dir / "checkpoint-final"
        gen = generate_with_logprobs(
            ckpt, prompt="Transformers", max_new_tokens=4, device_pref="cpu", seed=1
        )
        assert len(gen.tokens) >= 1
        gguf = export_gguf(ckpt, tmp_path / f"{strat}.gguf", dtype="q8_0")
        hdr = inspect_gguf_header(gguf.output_path)
        assert hdr["metadata"]["general.architecture"] == "llama"

        import json

        losses[strat] = json.loads(result_json)["final_train_loss"]

    # DDP and FSDP2 should match numerically on identical deterministic seeds
    assert abs(losses["ddp"] - losses["fsdp"]) < 1e-4


def test_bf16_grad_accum_checkpointed_posttrain(tmp_path: Path) -> None:
    spec = _tiny_llama_spec(name="posttrain-2b-ready")
    build = run_e2e_build(
        spec=spec,
        work_dir=tmp_path / "base",
        vocab_size=512,
        train_config=PretrainRunConfig(
            device="cpu",
            max_steps=4,
            seq_len=32,
            micro_batch_size=2,
            activation_checkpointing="full",
            sample_tokens=0,
        ),
        export_gguf_dtype=None,
    )
    base_ckpt = build.training.checkpoint_dir

    sft = run_sft(
        base_ckpt,
        tmp_path / "sft_bf16",
        max_steps=8,
        lr=3e-3,
        lora=LoraConfig(rank=4, alpha=8.0),
        device_pref="cpu",
        precision="bf16",
        grad_accum_steps=2,
        activation_checkpointing=True,
        chat_template="default",
    )
    assert sft.precision == "bf16"
    assert sft.final_loss < sft.initial_loss

    dpo = run_dpo(
        sft.checkpoint_dir,
        tmp_path / "dpo_bf16",
        max_steps=6,
        lr=1e-3,
        lora=LoraConfig(rank=4, alpha=8.0),
        device_pref="cpu",
        precision="bf16",
        grad_accum_steps=2,
        activation_checkpointing=True,
    )
    assert dpo.precision == "bf16"
    assert dpo.final_loss < dpo.initial_loss

    grpo = run_grpo(
        dpo.checkpoint_dir,
        tmp_path / "grpo_bf16",
        group_size=2,
        max_new_tokens=4,
        max_steps=3,
        lr=5e-4,
        lora=LoraConfig(rank=4, alpha=8.0),
        device_pref="cpu",
        precision="bf16",
        activation_checkpointing=True,
    )
    assert grpo.precision == "bf16"
    assert grpo.steps_completed == 3


@pytest.mark.skipif(not mlx_available(), reason="Apple MLX only runs on Apple Silicon")
def test_mlx_bf16_checkpointed_pretrain_and_native_mlx_lora_sft(tmp_path: Path) -> None:
    spec = _tiny_llama_spec(name="mlx-bf16-scale")
    corpus = get_sample_corpus(repeat=15)
    tok, _ = train_bpe_tokenizer(corpus, tmp_path / "tok", vocab_size=512)
    build_memmap_shards(corpus, tok, tmp_path / "shards", shard_size_tokens=300)

    # 1. MLX BF16 + mx.checkpoint pretraining over multi-shard dataset
    pre = run_mlx_pretrain(
        spec=spec,
        shard_dir=tmp_path / "shards",
        tokenizer_path_or_dir=tmp_path / "tok",
        config=PretrainRunConfig(
            run_name="mlx-bf16",
            output_dir=str(tmp_path / "mlx_pre"),
            max_steps=12,
            seq_len=32,
            micro_batch_size=4,
            grad_accum_steps=2,
            lr=3e-3,
            warmup_steps=2,
            precision="bf16",
            activation_checkpointing="full",
            eval_interval=6,
            sample_tokens=0,
        ),
    )
    assert pre.precision == "bf16"
    assert pre.final_train_loss < pre.metrics[0].train_loss

    # 2. Native MLX BF16 LoRA SFT + chat_template + cross-framework PyTorch adapter compat
    sft = run_mlx_sft(
        pre.checkpoint_dir,
        tmp_path / "mlx_sft",
        max_steps=15,
        lr=5e-3,
        lora=LoraConfig(rank=4, alpha=8.0),
        precision="bf16",
        grad_accum_steps=2,
        activation_checkpointing=True,
        chat_template="default",
    )
    assert sft.device == "mlx-metal"
    assert sft.precision == "bf16"
    assert sft.lora is not None and sft.lora.adapted_modules > 0
    assert sft.final_loss < sft.initial_loss
    assert sft.adapter_dir is not None

    # Cross-framework check: MLX-saved LoRA adapter loads cleanly into PyTorch!
    pt_model, _ = instantiate_model_from_spec(spec)
    loaded_summary = load_lora_adapter(pt_model, sft.adapter_dir, merge=True)
    assert loaded_summary.adapted_modules == sft.lora.adapted_modules

    # Export MLX SFT merged checkpoint to llama.cpp GGUF Q8_0 with embedded chat template!
    gguf = export_gguf(sft.checkpoint_dir, tmp_path / "mlx-chat-q8.gguf", dtype="q8_0")
    hdr = inspect_gguf_header(gguf.output_path)
    assert hdr["metadata"]["general.architecture"] == "llama"
    assert hdr["metadata"]["tokenizer.chat_template"] == DEFAULT_MOLD_CHAT_TEMPLATE
