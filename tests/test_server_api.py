from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from mold_core import get_preset
from mold_core.ir import AttentionMixer
from mold_server import create_app


def test_health_presets_and_hardware() -> None:
    client = TestClient(create_app())

    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["torch_available"] is True

    presets = client.get("/api/presets").json()
    assert len(presets) == 6
    names = {p["name"] for p in presets}
    expected = {"blank", "gpt2-124m", "llama-150m", "deepseek-mla-300m", "moe-300m", "hybrid-150m"}
    assert expected == names

    hw = client.get("/api/hardware").json()
    assert any(h["id"] == "apple-m5-24gb" for h in hw)


def test_analyze_codegen_and_meta_verify_endpoints() -> None:
    client = TestClient(create_app())
    spec = get_preset("deepseek-mla-300m")

    ana = client.post(
        "/api/analyze",
        json={
            "spec": spec.model_dump(mode="json"),
            "sim": {"seq_len": 4096, "micro_batch_size": 2},
        },
    )
    assert ana.status_code == 200
    report = ana.json()
    assert report["architecture_name"] == "deepseek-mla-300m"
    assert len(report["context_sweep"]) == 7

    cg = client.post("/api/codegen", json={"spec": spec.model_dump(mode="json")})
    assert cg.status_code == 200
    cg_data = cg.json()
    assert cg_data["valid"] is True
    assert "class MultiHeadLatentAttention" in cg_data["model_py"]

    mv = client.post("/api/verify/meta", json={"spec": spec.model_dump(mode="json")})
    assert mv.status_code == 200
    mv_data = mv.json()
    assert mv_data["available"] is True
    assert mv_data["verified"] is True
    expected = report["parameters"]["total_params"]
    assert mv_data["expected_params"] == mv_data["actual_params"] == expected
    assert mv_data["logits_shape"] == [2, 16, spec.vocab_size]


def test_codegen_returns_diagnostics_on_invalid_spec() -> None:
    client = TestClient(create_app())
    bad = get_preset("llama-150m")
    mixer = bad.stages[0].blocks[0].mixer
    assert isinstance(mixer, AttentionMixer)
    mixer.n_kv_heads = 5

    cg = client.post("/api/codegen", json={"spec": bad.model_dump(mode="json")})
    assert cg.status_code == 200
    data = cg.json()
    assert data["valid"] is False
    assert any(d["code"] == "E002" for d in data["diagnostics"])


def test_workspace_file_load_and_save(tmp_path: Path) -> None:
    arch_path = tmp_path / "arch.json"
    spec = get_preset("llama-150m")
    spec.save_json(arch_path)

    client = TestClient(create_app(arch_file=arch_path))
    ws = client.get("/api/workspace").json()
    assert ws["spec"]["name"] == "llama-150m"
    assert ws["arch_file"] == str(arch_path.resolve())

    spec.d_model = 1024
    save_res = client.post("/api/workspace/save", json={"spec": spec.model_dump(mode="json")})
    assert save_res.status_code == 200

    reloaded = client.get("/api/workspace").json()
    assert reloaded["spec"]["d_model"] == 1024


def test_runtime_tokenizer_train_playground_and_export_api(tmp_path: Path) -> None:
    import time

    client = TestClient(create_app(runs_dir=tmp_path / "runs"))

    # 1. Train & inspect BPE tokenizer
    tok_res = client.post(
        "/api/tokenizer/train",
        json={"vocab_size": 512, "use_sample_corpus": True},
    )
    assert tok_res.status_code == 200
    tok_data = tok_res.json()
    assert tok_data["manifest"]["actual_vocab_size"] <= 512
    assert len(tok_data["samples"]) == 3

    insp_res = client.post("/api/tokenizer/inspect", json={"text": "Transformers attention"})
    assert insp_res.status_code == 200
    assert insp_res.json()["token_count"] > 0

    # 2. Start background smoke-scaled MLA+MoE pretrain run and poll to completion
    spec = get_preset("deepseek-mla-300m")
    start_res = client.post(
        "/api/train/start",
        json={
            "spec": spec.model_dump(mode="json"),
            "run_name": "api-smoke",
            "max_steps": 8,
            "seq_len": 32,
            "micro_batch_size": 4,
            "vocab_size": 512,
            "smoke_scale": True,
            "export_gguf": True,
        },
    )
    assert start_res.status_code == 200

    status = start_res.json()
    deadline = time.time() + 30.0
    while status["state"] == "running" and time.time() < deadline:
        time.sleep(0.15)
        status = client.get("/api/train/status").json()

    assert status["state"] == "completed", status
    assert status["step"] == 8
    assert len(status["metrics"]) == 8
    ckpt_dir = status["checkpoint_dir"]
    assert ckpt_dir is not None

    # 3. Discover checkpoints & run Logprob Playground
    ckpts = client.get("/api/checkpoints").json()
    assert len(ckpts) >= 1

    gen_res = client.post(
        "/api/playground/generate",
        json={
            "checkpoint_dir": ckpt_dir,
            "prompt": "Transformers ",
            "max_new_tokens": 8,
            "temperature": 0.8,
            "top_k": 10,
        },
    )
    assert gen_res.status_code == 200
    gen_data = gen_res.json()
    assert len(gen_data["tokens"]) >= 1
    assert "entropy" in gen_data["tokens"][0]
    assert len(gen_data["tokens"][0]["top_candidates"]) == 5

    # 4. Trigger GGUF export
    exp_res = client.post(
        "/api/export",
        json={"checkpoint_dir": ckpt_dir, "format": "gguf_f16"},
    )
    assert exp_res.status_code == 200
    assert exp_res.json()["format"] == "gguf_f16"
