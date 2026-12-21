"""Regression tests covering all 20 architectural, runtime, security, and UI audit fixes."""

from __future__ import annotations

import json
import math
import urllib.error
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from fastapi.testclient import TestClient
from safetensors.torch import save_file

from mold_core.ir import (
    ArchitectureSpec,
    AttentionMixer,
    BlockSpec,
    BlockStage,
    DataPrepStageConfig,
    DenseFfn,
    ExportStageConfig,
    MlaMixer,
    ModelSourceConfig,
    MoEFfn,
    MoldProjectSpec,
    NormConfig,
    PosEncodingConfig,
    PretrainStageConfig,
    SftStageConfig,
    TokenizerStageConfig,
)
from mold_core.presets import get_preset
from mold_runtime import (
    LoraConfig,
    McqItem,
    PretrainRunConfig,
    SftExample,
    build_mlx_model,
    collect_urls,
    collect_wikipedia,
    evaluate_checkpoint,
    export_gguf,
    generate_with_logprobs,
    import_hf_checkpoint,
    import_hf_config,
    inject_lora,
    inspect_gguf_header,
    instantiate_model_from_spec,
    load_lora_adapter,
    mlx_available,
    run_dpo,
    run_e2e_build,
    run_mlx_pretrain,
    run_project_pipeline,
    run_sft,
    save_lora_adapter,
    train_bpe_tokenizer,
)
from mold_runtime.collector import _robots_allowed, _validate_public_url
from mold_runtime.curator import _MinHashLSH
from mold_runtime.export import _permute_neox_to_ggml_norm
from mold_runtime.posttrain import DpoExample, _sequence_completion_logprob
from mold_runtime.train import resolve_precision
from mold_server import create_app


def _tiny_llama(d_model: int = 64, seq_len: int = 32, dropout: float = 0.0) -> ArchitectureSpec:
    return ArchitectureSpec(
        name="tiny-llama",
        vocab_size=512,
        max_seq_len=seq_len,
        d_model=d_model,
        tie_word_embeddings=True,
        emb_dropout=dropout,
        pos_encoding=PosEncodingConfig(type="rope", rope_style="neox"),
        final_norm=NormConfig(type="rms_norm"),
        stages=[
            BlockStage(
                name="blocks",
                repeat=1,
                blocks=[
                    BlockSpec(
                        name="dec",
                        norm=NormConfig(type="rms_norm"),
                        mixer=AttentionMixer(
                            n_heads=2, n_kv_heads=2, head_dim=d_model // 2, dropout=dropout
                        ),
                        ffn=DenseFfn(activation="swiglu", intermediate_size=d_model * 2),
                    )
                ],
            )
        ],
    )


def test_gpt2_and_gemma_hf_weight_import_parity(tmp_path: Path) -> None:
    # 1. Mock HF GPT-2 checkpoint with real transposed Conv1D fused QKV weights
    gpt2_dir = tmp_path / "hf_gpt2"
    gpt2_dir.mkdir()
    d = 32
    inter = 64
    vocab = 128
    seq = 32
    (gpt2_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gpt2",
                "vocab_size": vocab,
                "n_positions": seq,
                "n_embd": d,
                "n_layer": 1,
                "n_head": 2,
                "n_inner": inter,
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    torch.manual_seed(0)
    gpt2_tensors = {
        "transformer.wte.weight": torch.randn(vocab, d),
        "transformer.wpe.weight": torch.randn(seq, d),
        "transformer.ln_f.weight": torch.ones(d),
        "transformer.ln_f.bias": torch.zeros(d),
        "transformer.h.0.ln_1.weight": torch.ones(d),
        "transformer.h.0.ln_1.bias": torch.zeros(d),
        "transformer.h.0.ln_2.weight": torch.ones(d),
        "transformer.h.0.ln_2.bias": torch.zeros(d),
        "transformer.h.0.attn.c_attn.weight": torch.randn(d, 3 * d),
        "transformer.h.0.attn.c_attn.bias": torch.randn(3 * d),
        "transformer.h.0.attn.c_proj.weight": torch.randn(d, d),
        "transformer.h.0.attn.c_proj.bias": torch.randn(d),
        "transformer.h.0.attn.bias": torch.tril(torch.ones(1, 1, seq, seq)),
        "transformer.h.0.mlp.c_fc.weight": torch.randn(d, inter),
        "transformer.h.0.mlp.c_fc.bias": torch.randn(inter),
        "transformer.h.0.mlp.c_proj.weight": torch.randn(inter, d),
        "transformer.h.0.mlp.c_proj.bias": torch.randn(d),
    }
    save_file(gpt2_tensors, str(gpt2_dir / "model.safetensors"))
    res_gpt2 = import_hf_checkpoint(gpt2_dir, tmp_path / "out_gpt2")
    assert res_gpt2.model_type == "gpt2"
    assert res_gpt2.mapped_tensors > 10
    assert res_gpt2.warnings  # missing tokenizer.json produces explicit warning

    # 2. Mock HF Gemma checkpoint with (1 + weight) RMSNorm and sqrt(d_model) embed scale
    gemma_dir = tmp_path / "hf_gemma"
    gemma_dir.mkdir()
    (gemma_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma",
                "vocab_size": vocab,
                "max_position_embeddings": seq,
                "hidden_size": d,
                "intermediate_size": inter,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "hidden_act": "gelu_pytorch_tanh",
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    gemma_tensors = {
        "model.embed_tokens.weight": torch.randn(vocab, d),
        "model.norm.weight": torch.zeros(d),  # Gemma zero -> standard RMSNorm 1.0
        "model.layers.0.input_layernorm.weight": torch.full((d,), 0.5),
        "model.layers.0.post_attention_layernorm.weight": torch.zeros(d),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(d, d),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(d, d),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(d, d),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(d, d),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(inter, d),
        "model.layers.0.mlp.up_proj.weight": torch.randn(inter, d),
        "model.layers.0.mlp.down_proj.weight": torch.randn(d, inter),
    }
    save_file(gemma_tensors, str(gemma_dir / "model.safetensors"))
    res_gemma = import_hf_checkpoint(gemma_dir, tmp_path / "out_gemma")
    gemma_spec = ArchitectureSpec.from_json_file(Path(res_gemma.checkpoint_dir) / "config.json")
    assert gemma_spec.embed_scale == pytest.approx(math.sqrt(d))
    from safetensors.torch import load_file

    loaded_w = load_file(str(Path(res_gemma.checkpoint_dir) / "model.safetensors"))
    assert torch.allclose(loaded_w["final_norm.weight"], torch.ones(d))
    assert torch.allclose(loaded_w["blocks.0.norm1.weight"], torch.full((d,), 1.5))

    # 3. Gemma2 is rejected explicitly instead of importing wrong math
    with pytest.raises(ValueError, match="gemma2"):
        import_hf_config({"model_type": "gemma2"})


def test_moe_eval_loss_excludes_router_aux_loss() -> None:
    spec = ArchitectureSpec(
        name="tiny-moe",
        vocab_size=128,
        max_seq_len=32,
        d_model=32,
        stages=[
            BlockStage(
                name="s",
                repeat=1,
                blocks=[
                    BlockSpec(
                        name="b",
                        mixer=MlaMixer(
                            n_heads=2,
                            kv_lora_rank=16,
                            qk_nope_head_dim=12,
                            qk_rope_head_dim=4,
                            v_head_dim=16,
                        ),
                        ffn=MoEFfn(
                            intermediate_size=32,
                            num_experts=4,
                            top_k=2,
                            router_aux_loss_coef=0.5,
                        ),
                    )
                ],
            )
        ],
    )
    model, _ = instantiate_model_from_spec(spec)
    x = torch.randint(0, 128, (2, 8))
    y = torch.randint(0, 128, (2, 8))

    model.train()
    _, train_loss = model(x, targets=y)
    model.eval()
    logits, eval_loss = model(x, targets=y)
    pure_ce = torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))

    assert train_loss is not None and eval_loss is not None
    assert torch.allclose(eval_loss, pure_ce, atol=1e-6)
    assert train_loss.item() > eval_loss.item()


def test_mlx_grad_accum_and_dropout_parity(tmp_path: Path) -> None:
    if not mlx_available():
        pytest.skip("Apple MLX not installed on this host")
    import mlx.core as mx

    spec = _tiny_llama(d_model=64, seq_len=32, dropout=0.1)
    model = build_mlx_model(spec)
    model.train()
    logits, _ = model(mx.zeros((2, 8), dtype=mx.int32))
    mx.eval(logits)
    assert logits.shape == (2, 8, spec.vocab_size)

    # Verify grad_accum_steps=2 accurately scales tokens_seen
    from mold_runtime import build_memmap_shards, get_sample_corpus

    corpus = get_sample_corpus(repeat=10)
    tok, _ = train_bpe_tokenizer(corpus, tmp_path / "tok", vocab_size=512)
    build_memmap_shards(corpus, tok, tmp_path / "shards")
    res = run_mlx_pretrain(
        spec,
        tmp_path / "shards",
        tmp_path / "tok",
        PretrainRunConfig(
            output_dir=str(tmp_path / "mlx_run"),
            max_steps=3,
            seq_len=16,
            micro_batch_size=2,
            grad_accum_steps=2,
            eval_interval=3,
            sample_tokens=0,
        ),
    )
    assert res.tokens_seen == 3 * 2 * 16 * 2


def test_posttrain_long_prompt_eval_bpb_lora_roundtrip_and_playground(tmp_path: Path) -> None:
    spec = _tiny_llama(d_model=64, seq_len=24, dropout=0.0)
    build = run_e2e_build(
        spec=spec,
        work_dir=tmp_path / "b",
        vocab_size=512,
        train_config=PretrainRunConfig(
            device="cpu",
            max_steps=4,
            seq_len=16,
            micro_batch_size=2,
            eval_interval=4,
            sample_tokens=0,
        ),
        export_gguf_dtype="q8_0",
    )
    ckpt = build.training.checkpoint_dir

    # #6 Standard llama.cpp GGUF layout + BPE merges + token_type + Q8_0 smaller than F16
    q8_art = next(e for e in build.exports if e.format == "gguf_q8_0")
    f16_art = export_gguf(ckpt, tmp_path / "model-f16.gguf", dtype="f16")
    header = inspect_gguf_header(q8_art.output_path)
    assert header["metadata"]["general.architecture"] == "llama"
    assert "token_embd.weight" in header["tensor_names"]
    assert "blk.0.attn_q.weight" in header["tensor_names"]
    assert "tokenizer.ggml.tokens" in header["metadata"]
    assert header["metadata"]["tokenizer.ggml.pre"] == "default"
    assert len(header["metadata"]["tokenizer.ggml.merges"]) > 0
    assert 3 in header["metadata"]["tokenizer.ggml.token_type"]
    assert q8_art.size_bytes < f16_art.size_bytes

    # #5 Overlong prompts are skipped instead of computing loss on prompt tokens
    model, _ = instantiate_model_from_spec(spec)
    lp_none = _sequence_completion_logprob(
        model, list(range(30)), [1, 2], 24, torch.device("cpu")
    )
    assert lp_none is None

    huge_prompt = "Transformers attention sequence token " * 30
    sft_res = run_sft(
        ckpt,
        tmp_path / "sft_skip",
        examples=[SftExample(prompt=huge_prompt, response="short")],
        max_steps=2,
        device_pref="cpu",
    )
    assert sft_res.steps_completed == 0

    dpo_res = run_dpo(
        ckpt,
        tmp_path / "dpo_skip",
        examples=[DpoExample(prompt=huge_prompt, chosen="a", rejected="b")],
        max_steps=2,
        device_pref="cpu",
    )
    assert dpo_res.steps_completed == 0

    # #8 Eval BPB counts only truncated scored bytes + left-truncates long MCQ prompts
    long_doc = "Transformers process token sequences. " * 40
    rep = evaluate_checkpoint(
        ckpt,
        eval_texts=[long_doc],
        mcq_items=[
            McqItem(
                id="long-mcq",
                prompt=huge_prompt,
                choices=["good answer", "bad answer"],
                answer_idx=0,
            )
        ],
        device_pref="cpu",
    )
    assert rep.eval_bytes < len(long_doc.encode("utf-8")) // 3
    assert all(s > -1e8 for s in rep.mcq_results[0].choice_scores)

    # #12 LoRA adapter save + load roundtrip reproduces exact logits
    base_m1, _ = instantiate_model_from_spec(spec)
    base_m2, _ = instantiate_model_from_spec(spec)
    base_m2.load_state_dict(base_m1.state_dict())

    lora_cfg = LoraConfig(rank=4, alpha=8.0)
    inject_lora(base_m1, lora_cfg)
    with torch.no_grad():
        for name, p in base_m1.named_parameters():
            if "lora_B" in name:
                p.fill_(0.05)
    adapter_dir = save_lora_adapter(base_m1, lora_cfg, tmp_path / "lora_delta")
    load_lora_adapter(base_m2, adapter_dir, merge=True)

    probe = torch.randint(0, 512, (1, 8))
    base_m1.eval()
    base_m2.eval()
    with torch.no_grad():
        out1, _ = base_m1(probe)
        out2, _ = base_m2(probe)
    assert torch.allclose(out1, out2, atol=1e-5)

    # #19 Playground top-k active probability matches renormalized top-k distribution
    gen = generate_with_logprobs(
        ckpt, prompt="Transformers ", max_new_tokens=3, temperature=0.8, top_k=3, device_pref="cpu"
    )
    for tok in gen.tokens:
        assert len(tok.top_candidates) == 3
        assert sum(c.prob for c in tok.top_candidates) == pytest.approx(1.0, abs=1e-3)


def test_collector_security_robots_fail_closed_and_minhash_exactness() -> None:
    # #9 SSRF protection blocks loopback, private, and link-local addresses
    for bad in (
        "http://127.0.0.1:8420/api/health",
        "http://localhost:8420/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
    ):
        with pytest.raises(ValueError):
            _validate_public_url(bad)

    # #9 Fail-closed robots.txt on 500/network error, allow on RFC 9309 404
    err_500 = RuntimeError("HTTP 500")
    err_500.__cause__ = urllib.error.HTTPError("https://a.test/robots.txt", 500, "Err", {}, None)
    with patch("mold_runtime.collector._http_get_bytes", side_effect=err_500):
        assert _robots_allowed("https://a.test/page", {}) is False

    err_404 = RuntimeError("HTTP 404")
    err_404.__cause__ = urllib.error.HTTPError(
        "https://b.test/robots.txt", 404, "Not Found", {}, None
    )
    with patch("mold_runtime.collector._http_get_bytes", side_effect=err_404):
        assert _robots_allowed("https://b.test/page", {}) is True

    # #9 URL collector respects max_mb cap
    big_html = b"<html><body><p>" + (b"word " * 1000) + b"</p></body></html>"
    with patch("mold_runtime.collector._http_get_bytes", return_value=big_html):
        docs, _ = collect_urls(
            ["https://example.org/1", "https://example.org/2", "https://example.org/3"],
            respect_robots=False,
            max_docs=3,
            max_mb=0.004,  # ~4KB -> stops after 1 doc (~5KB)
        )
    assert len(docs) == 1

    # #9 Wikipedia search paginates past 50 results via sroffset
    page1 = {
        "query": {"search": [{"title": f"Art{i}"} for i in range(50)]},
        "continue": {"sroffset": 50},
    }
    page2 = {"query": {"search": [{"title": f"Art{i}"} for i in range(50, 55)]}}
    extract_resp = {"query": {"pages": {"1": {"title": "Art", "extract": "Body text."}}}}
    side_effects = [page1, page2] + [extract_resp] * 55
    with patch("mold_runtime.collector._http_get_json", side_effect=side_effects):
        wdocs = collect_wikipedia(lang="en", query="llm", max_docs=55)
    assert len(wdocs) == 55

    # #10 MinHash matches arbitrary-precision universal hash with zero uint64 overflow
    lsh = _MinHashLSH(num_perm=16, bands=4, threshold=0.8)
    shingles = {(1 << 63) - 123, (1 << 62) + 999, 42}
    sig = lsh._signature(shingles)
    p = lsh._MERSENNE_PRIME
    for j in range(16):
        a = int(lsh._a[j])
        b = int(lsh._b[j])
        expected = min(((h % p) * a + b) % p for h in shingles)
        assert int(sig[j]) == expected


def test_declarative_mold_yaml_pipeline_vocab_floor_precision_and_spec_validate(
    tmp_path: Path,
) -> None:
    # #15 Honest precision on CPU
    assert resolve_precision("fp16", torch.device("cpu")) == "fp32"

    # #17 Vocab floor fails upfront
    with pytest.raises(ValueError, match="260"):
        train_bpe_tokenizer(["hello world"], tmp_path / "bad_tok", vocab_size=100)
    with pytest.raises(ValueError, match="260"):
        run_e2e_build(_tiny_llama(), tmp_path / "bad_build", vocab_size=100)

    # #13 Server /api/spec/validate rejects partial JSON before frontend crashes
    client = TestClient(create_app(runs_dir=tmp_path / "runs"))
    bad_spec_res = client.post("/api/spec/validate", json={"name": "broken", "stages": []})
    assert bad_spec_res.status_code == 422
    assert (
        client.post("/api/spec/validate", json=get_preset("llama-150m").model_dump()).status_code
        == 200
    )

    # #11 Real `mold.yaml` declarative pipeline executes all stages end-to-end
    proj_dir = tmp_path / "my_llm"
    proj_dir.mkdir()
    _tiny_llama(d_model=64, seq_len=32).save_json(proj_dir / "arch.json")
    proj = MoldProjectSpec(
        project="my_llm",
        model=ModelSourceConfig(source="scratch", arch="./arch.json"),
        pipeline=[
            TokenizerStageConfig(vocab_size=512),
            DataPrepStageConfig(seq_len=16),
            PretrainStageConfig(micro_batch_size=2, grad_accum_steps=1, max_tokens=128),
            SftStageConfig(max_steps=2),
            ExportStageConfig(targets=["safetensors", "gguf_q8_0"]),
        ],
    )
    yaml_path = proj.save_yaml(proj_dir / "mold.yaml")

    # Missing input files must raise FileNotFoundError (no silent fake-corpus fallback)
    with pytest.raises(FileNotFoundError, match="No input corpus files matched"):
        run_project_pipeline(yaml_path, max_steps_override=2, device="cpu")

    # Path traversal in stage.output must be rejected
    bad_proj = proj.model_copy(deep=True)
    bad_proj.pipeline[0].output = "../escape"  # type: ignore[union-attr]
    bad_yaml = bad_proj.save_yaml(proj_dir / "bad_mold.yaml")
    with pytest.raises(ValueError, match="escapes work_dir"):
        run_project_pipeline(bad_yaml, max_steps_override=2, use_sample_corpus=True, device="cpu")

    # Refusing runaway Chinchilla step count on built-in tiny sample corpus without --max-steps
    huge_proj = proj.model_copy(deep=True)
    huge_proj.pipeline[2].max_tokens = 10_000_000  # type: ignore[union-attr]
    huge_yaml = huge_proj.save_yaml(proj_dir / "huge_mold.yaml")
    with pytest.raises(ValueError, match="--max-steps"):
        run_project_pipeline(huge_yaml, use_sample_corpus=True, device="cpu")

    # Explicit opt-in with sample corpus & max_steps_override succeeds end-to-end
    res = run_project_pipeline(
        yaml_path, max_steps_override=2, use_sample_corpus=True, device="cpu"
    )
    assert res.executed_stages == ["tokenizer_train", "data_prep", "pretrain", "sft", "export"]
    assert res.active_checkpoint is not None
    assert len(res.posttrain_results) == 1
    assert {e.format for e in res.exports} == {"safetensors", "gguf_q8_0"}


def test_generate_safe_mla_asymmetric_rope_and_mlx_moe_tie_free() -> None:
    import numpy as np

    # 1. MoldLLM.generate handles temperature=0.0 and top_k=0 without crashing
    spec = _tiny_llama(d_model=32, seq_len=16)
    model, _ = instantiate_model_from_spec(spec)
    model.eval()
    idx = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out_greedy = model.generate(idx, max_new_tokens=3, temperature=0.0, top_k=0)
    out_topk0 = model.generate(idx, max_new_tokens=3, temperature=0.8, top_k=0)
    assert out_greedy.shape == (1, 6)
    assert out_topk0.shape == (1, 6)

    # 2. PyTorch MLA with asymmetric qk_head_dim (32) != v_head_dim (16) and rope_style parity
    def _mla_spec(rope_style: str) -> ArchitectureSpec:
        return ArchitectureSpec(
            name=f"mla-{rope_style}",
            vocab_size=128,
            max_seq_len=32,
            d_model=32,
            pos_encoding=PosEncodingConfig(type="rope", rope_style=rope_style),  # type: ignore[arg-type]
            stages=[
                BlockStage(
                    name="s",
                    repeat=1,
                    blocks=[
                        BlockSpec(
                            name="b",
                            mixer=MlaMixer(
                                n_heads=2,
                                kv_lora_rank=16,
                                qk_nope_head_dim=24,
                                qk_rope_head_dim=8,
                                v_head_dim=16,
                                dropout=0.1,
                            ),
                            ffn=MoEFfn(
                                intermediate_size=32,
                                num_experts=4,
                                top_k=2,
                                router_aux_loss_coef=0.1,
                            ),
                        )
                    ],
                )
            ],
        )

    torch.manual_seed(123)
    m_inter, _ = instantiate_model_from_spec(_mla_spec("interleaved"))
    m_neox, _ = instantiate_model_from_spec(_mla_spec("neox"))
    m_neox.load_state_dict(m_inter.state_dict())
    m_inter.eval()
    m_neox.eval()
    x = torch.randint(0, 128, (2, 8))
    with torch.no_grad():
        y_inter, _ = m_inter(x)
        y_neox, _ = m_neox(x)
    assert y_inter.shape == (2, 8, 128)
    assert not torch.allclose(y_inter, y_neox, atol=1e-4)

    # 3. GGUF neox -> GGML_ROPE_TYPE_NORM permutation exactness
    w = np.arange(2 * 8 * 4, dtype=np.float32).reshape(16, 4)
    perm = _permute_neox_to_ggml_norm(w, n_heads=2)
    # Head 0 neox rows: [re0, re1, re2, re3, im0, im1, im2, im3]
    # Interleaved rows: [re0, im0, re1, im1, re2, im2, re3, im3]
    assert np.array_equal(perm[0], w[0])
    assert np.array_equal(perm[1], w[4])
    assert np.array_equal(perm[2], w[1])
    assert np.array_equal(perm[3], w[5])

    # 4. MLXMoE tie-free Top-K + MLXMLA rope_style/dropout
    if mlx_available():
        import mlx.core as mx

        mlx_m = build_mlx_model(_mla_spec("neox"))
        # Force exact 4-way tie in MoE router logits (all zeros)
        moe = mlx_m.blocks[0].ffn
        moe.router.weight = mx.zeros_like(moe.router.weight)
        mlx_m.train()
        out, aux = mlx_m(mx.array([[1, 2, 3, 4]], dtype=mx.int32))
        mx.eval(out, aux)
        # With 4-way tie: p_i = 0.25 for all i, exact top_k=2 => sum(f_i) == 1.0 =>
        # aux = coef * E * sum(f_i * 0.25) = 0.1 * 4 * 0.25 = 0.10 (NOT 0.20 from 4-expert tie!)
        assert float(aux.item()) == pytest.approx(0.1, abs=1e-4)


def test_qknorm_eps_smoke_embed_scale_cors_and_posttrain_stop(tmp_path: Path) -> None:
    import threading

    from mold_server.runtime_routes import _scale_spec_for_smoke, _unique_tag

    # #6 QK-Norm eps follows block.norm.eps (critical for Qwen3 rms_norm_eps=1e-6)
    spec = _tiny_llama(d_model=64, seq_len=32)
    spec.stages[0].blocks[0].norm = NormConfig(type="rms_norm", eps=1e-6)
    spec.stages[0].blocks[0].mixer.qk_norm = True  # type: ignore[union-attr]
    pt_model, _ = instantiate_model_from_spec(spec)
    assert pt_model.blocks[0].mixer.q_norm.eps == pytest.approx(1e-6)
    assert pt_model.blocks[0].mixer.k_norm.eps == pytest.approx(1e-6)
    if mlx_available():
        mlx_m = build_mlx_model(spec)
        assert mlx_m.blocks[0].mixer.q_norm.eps == pytest.approx(1e-6)

    # #10 Smoke-scale rescales embed_scale proportionally to sqrt(d_model) & unique dir tags
    big = get_preset("llama-150m").model_copy(deep=True)
    big.embed_scale = math.sqrt(big.d_model)
    smoked = _scale_spec_for_smoke(big, vocab_size=512)
    assert smoked.embed_scale == pytest.approx(math.sqrt(smoked.d_model))
    tags = {_unique_tag() for _ in range(10)}
    assert len(tags) == 10

    # #12 Dynamic localhost/127.0.0.1 CORS allows arbitrary local ports (e.g. 8421)
    client = TestClient(create_app(runs_dir=tmp_path / "runs"))
    ok_cors = client.get("/api/health", headers={"Origin": "http://127.0.0.1:8421"})
    assert ok_cors.headers.get("access-control-allow-origin") == "http://127.0.0.1:8421"
    bad_cors = client.get("/api/health", headers={"Origin": "https://evil.example.com"})
    assert "access-control-allow-origin" not in bad_cors.headers

    # #11 Cooperative stop_event halts SFT cleanly before running steps
    build = run_e2e_build(
        spec=_tiny_llama(d_model=64, seq_len=24),
        work_dir=tmp_path / "b",
        vocab_size=512,
        train_config=PretrainRunConfig(
            device="cpu",
            max_steps=2,
            seq_len=16,
            micro_batch_size=2,
            eval_interval=2,
            sample_tokens=0,
        ),
        export_gguf_dtype=None,
    )
    stop_ev = threading.Event()
    stop_ev.set()
    stopped = run_sft(
        build.training.checkpoint_dir,
        tmp_path / "sft_stopped",
        max_steps=10,
        device_pref="cpu",
        stop_event=stop_ev,
    )
    assert stopped.steps_completed == 0


def test_gemma_logits_parity_q8_dequant_lora_freeze_korean_bpb_and_cuda_bf16(
    tmp_path: Path,
) -> None:
    import struct

    import numpy as np
    import torch.nn.functional as F

    from mold_runtime.eval_suite import _exact_scored_token_bytes
    from mold_runtime.export import _is_llama_gguf_compatible, _quantize_q8_0
    from mold_runtime.lora import merge_lora

    # 1. GGUF qk_norm=True must NOT claim llama.cpp `llama` architecture
    spec_qknorm = _tiny_llama()
    spec_qknorm.stages[0].blocks[0].mixer.qk_norm = True  # type: ignore[union-attr]
    assert _is_llama_gguf_compatible(spec_qknorm) is False
    assert _is_llama_gguf_compatible(_tiny_llama()) is True

    # 2. Q8_0 exact block dequantization matches GGML 34-byte block_q8_0 spec
    rng = np.random.default_rng(7)
    weights = rng.normal(0.0, 1.0, size=(4, 64)).astype(np.float32)
    q8_bytes = _quantize_q8_0(weights)
    assert len(q8_bytes) == (weights.size // 32) * 34
    deq_blocks = []
    for off in range(0, len(q8_bytes), 34):
        (scale,) = struct.unpack_from("<e", q8_bytes, off)
        quants = np.frombuffer(q8_bytes[off + 2 : off + 34], dtype=np.int8).astype(np.float32)
        deq_blocks.append(quants * float(scale))
    reconstructed = np.concatenate(deq_blocks).reshape(weights.shape)
    assert np.max(np.abs(reconstructed - weights)) < 0.025

    # 3. Gemma exact forward logits parity (RMSNorm(1+w), sqrt(d_model), gelu_pytorch_tanh, neox)
    d, inter, vocab, seq, n_heads = 32, 64, 128, 16, 2
    head_dim = d // n_heads
    torch.manual_seed(42)
    gemma_dir = tmp_path / "gemma_logits"
    gemma_dir.mkdir()
    (gemma_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "gemma",
                "vocab_size": vocab,
                "max_position_embeddings": seq,
                "hidden_size": d,
                "intermediate_size": inter,
                "num_hidden_layers": 1,
                "num_attention_heads": n_heads,
                "num_key_value_heads": n_heads,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "hidden_act": "gelu_pytorch_tanh",
                "tie_word_embeddings": True,
            }
        ),
        encoding="utf-8",
    )
    gw = {
        "model.embed_tokens.weight": torch.randn(vocab, d) * 0.1,
        "model.norm.weight": torch.randn(d) * 0.1,
        "model.layers.0.input_layernorm.weight": torch.randn(d) * 0.1,
        "model.layers.0.post_attention_layernorm.weight": torch.randn(d) * 0.1,
        "model.layers.0.self_attn.q_proj.weight": torch.randn(d, d) * 0.1,
        "model.layers.0.self_attn.k_proj.weight": torch.randn(d, d) * 0.1,
        "model.layers.0.self_attn.v_proj.weight": torch.randn(d, d) * 0.1,
        "model.layers.0.self_attn.o_proj.weight": torch.randn(d, d) * 0.1,
        "model.layers.0.mlp.gate_proj.weight": torch.randn(inter, d) * 0.1,
        "model.layers.0.mlp.up_proj.weight": torch.randn(inter, d) * 0.1,
        "model.layers.0.mlp.down_proj.weight": torch.randn(d, inter) * 0.1,
    }
    save_file(gw, str(gemma_dir / "model.safetensors"))
    imp = import_hf_checkpoint(gemma_dir, tmp_path / "gemma_mold")
    gspec = ArchitectureSpec.from_json_file(Path(imp.checkpoint_dir) / "config.json")
    assert gspec.stages[0].blocks[0].ffn.activation == "geglu_tanh"

    from safetensors.torch import load_model

    gmodel, _ = instantiate_model_from_spec(gspec)
    load_model(gmodel, str(Path(imp.checkpoint_dir) / "model.safetensors"))
    gmodel.eval()

    ids = torch.tensor([[3, 17, 42, 9]], dtype=torch.long)
    with torch.no_grad():
        mold_logits, _ = gmodel(ids)

        # Reference HF Gemma forward pass from raw `gw`
        def _gemma_rms(x_in: torch.Tensor, w_raw: torch.Tensor) -> torch.Tensor:
            inv = (x_in.float().pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt()
            return (x_in.float() * inv).to(x_in.dtype) * (1.0 + w_raw)

        h = F.embedding(ids, gw["model.embed_tokens.weight"]) * math.sqrt(d)
        h_n = _gemma_rms(h, gw["model.layers.0.input_layernorm.weight"])
        q = (
            F.linear(h_n, gw["model.layers.0.self_attn.q_proj.weight"])
            .view(1, 4, n_heads, head_dim)
            .transpose(1, 2)
        )
        k = (
            F.linear(h_n, gw["model.layers.0.self_attn.k_proj.weight"])
            .view(1, 4, n_heads, head_dim)
            .transpose(1, 2)
        )
        v = (
            F.linear(h_n, gw["model.layers.0.self_attn.v_proj.weight"])
            .view(1, 4, n_heads, head_dim)
            .transpose(1, 2)
        )
        inv_f = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        frq = torch.outer(torch.arange(4, dtype=torch.float32), inv_f)
        cs, sn = frq.cos()[None, None, :, :], frq.sin()[None, None, :, :]
        half = head_dim // 2
        q = torch.cat(
            [q[..., :half] * cs - q[..., half:] * sn, q[..., half:] * cs + q[..., :half] * sn],
            dim=-1,
        )
        k = torch.cat(
            [k[..., :half] * cs - k[..., half:] * sn, k[..., half:] * cs + k[..., :half] * sn],
            dim=-1,
        )
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).reshape(1, 4, d)
        h = h + F.linear(attn, gw["model.layers.0.self_attn.o_proj.weight"])
        h_n2 = _gemma_rms(h, gw["model.layers.0.post_attention_layernorm.weight"])
        gate = F.gelu(
            F.linear(h_n2, gw["model.layers.0.mlp.gate_proj.weight"]), approximate="tanh"
        )
        up = F.linear(h_n2, gw["model.layers.0.mlp.up_proj.weight"])
        h = h + F.linear(gate * up, gw["model.layers.0.mlp.down_proj.weight"])
        ref_logits = F.linear(
            _gemma_rms(h, gw["model.norm.weight"]), gw["model.embed_tokens.weight"]
        )

    assert torch.allclose(mold_logits, ref_logits, atol=1e-5)

    # 4. LoRA merge preserves frozen base `requires_grad=False` by default
    m_lora, _ = instantiate_model_from_spec(_tiny_llama(d_model=32, seq_len=16))
    inject_lora(m_lora, LoraConfig(rank=4, alpha=8.0))
    merge_lora(m_lora)
    assert not any(p.requires_grad for p in m_lora.parameters())

    # 5. Eval BPB exact byte count on split Korean multibyte UTF-8 tokens (no U+FFFD inflation)
    tok, _ = train_bpe_tokenizer(["ascii only sample text"], tmp_path / "byte_tok", vocab_size=260)
    enc = tok.encode("생성형")  # 3 Korean chars = 9 UTF-8 bytes -> 9 single-byte tokens
    assert len(enc.ids) == 9
    assert _exact_scored_token_bytes(tok, enc.ids[1:], enc.tokens[1:]) == 8

    # 6. Explicit CUDA bf16 falls back to fp16 when GPU lacks bf16 support
    with patch("torch.cuda.is_bf16_supported", return_value=False):
        assert resolve_precision("bf16", torch.device("cuda")) == "fp16"

    # 7. mold.yaml missing SFT dataset raises FileNotFoundError when use_sample_corpus=False
    pdir = tmp_path / "proj_missing_sft"
    (pdir / "data" / "raw").mkdir(parents=True)
    (pdir / "data" / "raw" / "c.txt").write_text("Transformers pretrain corpus text.\n\n" * 40)
    _tiny_llama(d_model=64, seq_len=24).save_json(pdir / "arch.json")
    proj = MoldProjectSpec(
        project="missing-sft",
        model=ModelSourceConfig(source="scratch", arch="./arch.json"),
        pipeline=[
            TokenizerStageConfig(vocab_size=512, input="./data/raw/*.txt"),
            DataPrepStageConfig(seq_len=16, input="./data/raw/*.txt"),
            PretrainStageConfig(micro_batch_size=2, grad_accum_steps=1, max_tokens=64),
            SftStageConfig(dataset="./data/does_not_exist.jsonl", max_steps=1),
        ],
    )
    ypath = proj.save_yaml(pdir / "mold.yaml")
    with pytest.raises(FileNotFoundError, match="Post-training dataset not found"):
        run_project_pipeline(ypath, max_steps_override=1, use_sample_corpus=False, device="cpu")
