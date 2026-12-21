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
    assert len(presets) == 5
    names = {p["name"] for p in presets}
    assert {"gpt2-124m", "llama-150m", "deepseek-mla-300m", "moe-300m", "hybrid-150m"} == names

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
