"""Tests for Hugging Face open-weight import, native LoRA merge parity, and SFT/DPO/GRPO."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from mold_core import analyze
from mold_core.ir import (
    ArchitectureSpec,
    AttentionMixer,
    BlockSpec,
    BlockStage,
    DenseFfn,
    NormConfig,
    PosEncodingConfig,
)
from mold_runtime import (
    LoraConfig,
    PretrainRunConfig,
    generate_with_logprobs,
    get_sample_corpus,
    import_hf_checkpoint,
    import_hf_config,
    inject_lora,
    instantiate_model_from_spec,
    merge_lora,
    run_dpo,
    run_e2e_build,
    run_grpo,
    run_sft,
    train_bpe_tokenizer,
)
from mold_server import create_app


def test_import_hf_configs_llama_qwen3_gpt2() -> None:
    llama_spec = import_hf_config(
        {
            "model_type": "llama",
            "_name_or_path": "meta-llama/Llama-3.2-1B",
            "vocab_size": 128256,
            "hidden_size": 2048,
            "intermediate_size": 8192,
            "num_hidden_layers": 16,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "max_position_embeddings": 131072,
            "rope_theta": 500000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": True,
        }
    )
    assert llama_spec.name == "Llama-3.2-1B"
    assert llama_spec.total_layers == 16
    assert llama_spec.pos_encoding.rope_style == "neox"
    assert analyze(llama_spec).is_valid

    qwen3_spec = import_hf_config(
        {
            "model_type": "qwen3",
            "vocab_size": 151936,
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "tie_word_embeddings": True,
        }
    )
    mixer = qwen3_spec.stages[0].blocks[0].mixer
    assert isinstance(mixer, AttentionMixer)
    assert mixer.qk_norm is True and mixer.head_dim == 128
    assert analyze(qwen3_spec).is_valid

    gpt2_spec = import_hf_config(
        {
            "model_type": "gpt2",
            "vocab_size": 50257,
            "n_embd": 768,
            "n_layer": 12,
            "n_head": 12,
            "n_positions": 1024,
        }
    )
    assert analyze(gpt2_spec).parameters.total_params == 124_439_808


def test_import_synthetic_hf_llama_safetensors_checkpoint(tmp_path: Path) -> None:
    """Create a real HF-layout Llama safetensors dir and import it into Mold."""
    hf_dir = tmp_path / "hf_llama"
    hf_dir.mkdir()
    d, inter, vocab, heads, kv_heads = 64, 128, 512, 4, 2
    hd = d // heads

    hf_cfg = {
        "model_type": "llama",
        "vocab_size": vocab,
        "hidden_size": d,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
    }
    (hf_dir / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")
    train_bpe_tokenizer(get_sample_corpus(repeat=5), hf_dir, vocab_size=vocab)

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab, d) * 0.02,
        "model.norm.weight": torch.ones(d),
    }
    for i in range(2):
        tensors[f"model.layers.{i}.input_layernorm.weight"] = torch.ones(d)
        tensors[f"model.layers.{i}.post_attention_layernorm.weight"] = torch.ones(d)
        tensors[f"model.layers.{i}.self_attn.q_proj.weight"] = torch.randn(heads * hd, d) * 0.02
        tensors[f"model.layers.{i}.self_attn.k_proj.weight"] = torch.randn(kv_heads * hd, d) * 0.02
        tensors[f"model.layers.{i}.self_attn.v_proj.weight"] = torch.randn(kv_heads * hd, d) * 0.02
        tensors[f"model.layers.{i}.self_attn.o_proj.weight"] = torch.randn(d, heads * hd) * 0.02
        tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = torch.randn(inter, d) * 0.02
        tensors[f"model.layers.{i}.mlp.up_proj.weight"] = torch.randn(inter, d) * 0.02
        tensors[f"model.layers.{i}.mlp.down_proj.weight"] = torch.randn(d, inter) * 0.02
    save_file(tensors, str(hf_dir / "model.safetensors"))

    imported = import_hf_checkpoint(hf_dir, tmp_path / "mold_ckpt", name="tiny-hf-llama")
    assert imported.model_type == "llama"
    assert imported.mapped_tensors == len(tensors)
    assert imported.skipped_tensors == []

    # Imported checkpoint immediately runs in Mold Playground!
    gen = generate_with_logprobs(imported.checkpoint_dir, prompt="Hello ", max_new_tokens=6, seed=1)
    assert len(gen.tokens) >= 1


def test_lora_exact_mathematical_merge_parity() -> None:
    spec = ArchitectureSpec(
        name="lora-parity",
        vocab_size=256,
        max_seq_len=32,
        d_model=64,
        pos_encoding=PosEncodingConfig(type="rope"),
        final_norm=NormConfig(type="rms_norm"),
        stages=[
            BlockStage(
                repeat=2,
                blocks=[
                    BlockSpec(
                        mixer=AttentionMixer(n_heads=4, n_kv_heads=2, head_dim=16),
                        ffn=DenseFfn(activation="swiglu", intermediate_size=128),
                    )
                ],
            )
        ],
    )
    model, _ = instantiate_model_from_spec(spec)
    summary = inject_lora(model, LoraConfig(rank=4, alpha=8.0))
    assert summary.adapted_modules == 14  # 2 layers * (4 attn + 3 swiglu)
    assert 0 < summary.trainable_params < summary.total_params

    # Set non-zero lora_B weights so delta is active
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.05)

    model.eval()
    x = torch.randint(0, 256, (2, 8))
    with torch.no_grad():
        logits_lora, _ = model(x)

    merged_count = merge_lora(model)
    assert merged_count == 14
    with torch.no_grad():
        logits_merged, _ = model(x)

    assert torch.allclose(logits_lora, logits_merged, atol=1e-5)


def test_sft_dpo_grpo_and_posttrain_api(tmp_path: Path) -> None:
    spec = ArchitectureSpec(
        name="tiny-posttrain",
        vocab_size=512,
        max_seq_len=64,
        d_model=64,
        pos_encoding=PosEncodingConfig(type="rope"),
        final_norm=NormConfig(type="rms_norm"),
        stages=[
            BlockStage(
                repeat=2,
                blocks=[
                    BlockSpec(
                        mixer=AttentionMixer(n_heads=4, n_kv_heads=2, head_dim=16),
                        ffn=DenseFfn(activation="swiglu", intermediate_size=128),
                    )
                ],
            )
        ],
    )
    base_build = run_e2e_build(
        spec=spec,
        work_dir=tmp_path / "base",
        vocab_size=512,
        train_config=PretrainRunConfig(
            device="cpu", max_steps=6, seq_len=32, micro_batch_size=2, sample_tokens=0
        ),
        export_gguf_dtype=None,
    )
    base_ckpt = base_build.training.checkpoint_dir

    # 1. LoRA SFT with default chat template (loss should drop & persist template)
    sft_res = run_sft(
        base_ckpt,
        tmp_path / "sft",
        max_steps=12,
        lr=3e-3,
        lora=LoraConfig(rank=4, alpha=8.0),
        device_pref="cpu",
        chat_template="default",
    )
    assert sft_res.final_loss < sft_res.initial_loss
    assert sft_res.adapter_dir is not None
    assert (Path(sft_res.adapter_dir) / "adapter.safetensors").is_file()
    assert (Path(sft_res.checkpoint_dir) / "chat_template.jinja").is_file()

    # 2. LoRA DPO (preference reward margin increases, loss drops, chat_template preserved)
    dpo_res = run_dpo(
        sft_res.checkpoint_dir,
        tmp_path / "dpo",
        max_steps=10,
        lr=1e-3,
        lora=LoraConfig(rank=4, alpha=8.0),
        device_pref="cpu",
    )
    assert dpo_res.final_loss < dpo_res.initial_loss
    assert dpo_res.final_aux_metric > 0.0
    assert (Path(dpo_res.checkpoint_dir) / "chat_template.jinja").is_file()

    # Verify GGUF export automatically embeds tokenizer.chat_template + EOT + add_bos_token
    from mold_runtime import DEFAULT_MOLD_CHAT_TEMPLATE, export_gguf, inspect_gguf_header

    chat_gguf = export_gguf(dpo_res.checkpoint_dir, tmp_path / "chat-q8.gguf", dtype="q8_0")
    hdr = inspect_gguf_header(chat_gguf.output_path)
    meta = hdr["metadata"]
    assert meta["tokenizer.chat_template"] == DEFAULT_MOLD_CHAT_TEMPLATE
    assert meta["tokenizer.ggml.eot_token_id"] == meta["tokenizer.ggml.eos_token_id"]
    assert meta["tokenizer.ggml.add_bos_token"] is False
    assert meta["tokenizer.ggml.add_eos_token"] is False

    # 3. LoRA GRPO (RLVR group rollout + KL penalty)
    grpo_res = run_grpo(
        dpo_res.checkpoint_dir,
        tmp_path / "grpo",
        group_size=3,
        max_new_tokens=6,
        max_steps=4,
        lr=5e-4,
        lora=LoraConfig(rank=4, alpha=8.0),
        device_pref="cpu",
    )
    assert grpo_res.steps_completed == 4
    assert grpo_res.metrics[-1].kl_div is not None

    # 4. Verify FastAPI `/api/posttrain/run` endpoint cleanly
    client = TestClient(create_app(runs_dir=tmp_path / "srv_runs"))
    api_res = client.post(
        "/api/posttrain/run",
        json={
            "checkpoint_dir": base_ckpt,
            "method": "sft",
            "max_steps": 5,
            "lr": 2e-3,
            "lora_rank": 4,
            "device": "cpu",
        },
    )
    assert api_res.status_code == 200
    assert api_res.json()["method"] == "sft"
    assert api_res.json()["lora"]["rank"] == 4
