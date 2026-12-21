"""Comprehensive exception-handling, resilience, and security boundary tests."""

from __future__ import annotations

import json
import socket
import time
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError
from safetensors.torch import save_model
from typer.testing import CliRunner

from mold_cli.main import app as cli_app
from mold_core.presets import get_preset
from mold_runtime import (
    CuratorConfig,
    collect_git_repo,
    collect_wikipedia,
    generate_with_logprobs,
    import_hf_checkpoint,
    import_hf_config,
    ingest_documents,
    inspect_gguf_header,
    iter_corpus_texts,
    list_checkpoints,
    resolve_device,
    train_bpe_tokenizer,
)
from mold_runtime.collector import _http_get_bytes
from mold_server import create_app

runner = CliRunner()


def test_server_blocks_spa_path_traversal(tmp_path: Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html>ok</html>", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP_SECRET", encoding="utf-8")

    app = create_app(static_dir=dist_dir, runs_dir=tmp_path / "runs")
    client = TestClient(app)

    # Normal asset/index works
    assert client.get("/").status_code == 200
    # Encoded traversal attempt must never leak parent file
    res = client.get("/%2e%2e/secret.txt")
    assert res.status_code in (404, 200)
    assert "TOP_SECRET" not in res.text


def test_server_handles_corrupt_workspace_and_manifests(tmp_path: Path) -> None:
    bad_arch = tmp_path / "bad_arch.json"
    bad_arch.write_text("{not valid json", encoding="utf-8")

    runs_dir = tmp_path / "runs"
    (runs_dir / "tokenizer").mkdir(parents=True)
    (runs_dir / "tokenizer" / "manifest.json").write_text("{broken", encoding="utf-8")

    # One broken checkpoint + one valid-looking checkpoint
    bad_ckpt = runs_dir / "broken_run" / "checkpoint-1"
    bad_ckpt.mkdir(parents=True)
    (bad_ckpt / "model.safetensors").write_bytes(b"stub")
    (bad_ckpt / "train_state.json").write_text("{broken json", encoding="utf-8")

    good_ckpt = runs_dir / "good_run" / "checkpoint-2"
    good_ckpt.mkdir(parents=True)
    (good_ckpt / "model.safetensors").write_bytes(b"stub")
    (good_ckpt / "train_state.json").write_text(
        json.dumps({"architecture_name": "ok-model", "step": 2}), encoding="utf-8"
    )

    app = create_app(arch_file=bad_arch, runs_dir=runs_dir)
    client = TestClient(app)

    ws_res = client.get("/api/workspace")
    assert ws_res.status_code == 422
    assert "detail" in ws_res.json()

    tok_res = client.get("/api/tokenizer/status")
    assert tok_res.status_code == 200
    assert tok_res.json()["trained"] is False

    ckpts_res = client.get("/api/checkpoints")
    assert ckpts_res.status_code == 200
    ckpts = ckpts_res.json()
    assert len(ckpts) == 1
    assert ckpts[0]["architecture_name"] == "ok-model"
    assert len(list_checkpoints(runs_dir)) == 1


def test_server_missing_checkpoints_and_bad_curator_config(tmp_path: Path) -> None:
    app = create_app(runs_dir=tmp_path / "runs")
    client = TestClient(app)
    missing = str(tmp_path / "does-not-exist")

    assert (
        client.post("/api/playground/generate", json={"checkpoint_dir": missing}).status_code == 404
    )
    assert client.post("/api/export", json={"checkpoint_dir": missing}).status_code == 404
    assert client.post("/api/posttrain/run", json={"checkpoint_dir": missing}).status_code == 404
    assert client.post("/api/eval/run", json={"checkpoint_dir": missing}).status_code == 404
    assert (
        client.post(
            "/api/eval/compare",
            json={"base_checkpoint": missing, "candidate_checkpoint": missing},
        ).status_code
        == 404
    )

    # Invalid CuratorConfig fails cleanly with 422
    bad_curate = client.post(
        "/api/curate",
        json={
            "documents": ["hello world sample text"],
            "config": {"min_chars": 500, "max_chars": 100},
        },
    )
    assert bad_curate.status_code == 422


def test_server_train_worker_never_sticks_running_on_pre_setup_error(tmp_path: Path) -> None:
    app = create_app(runs_dir=tmp_path / "runs")
    client = TestClient(app)
    spec = get_preset("llama-150m").model_dump()

    res = client.post(
        "/api/train/start",
        json={
            "spec": spec,
            "run_name": "../../escape-attempt",
            "max_steps": 2,
            "dataset_path": str(tmp_path / "missing_dataset.jsonl"),
        },
    )
    assert res.status_code == 200
    # Sanitized slug must not contain traversal characters
    assert ".." not in res.json()["run_name"]

    # Wait briefly for background thread to transition cleanly to "error"
    final_state = "running"
    last_err = None
    for _ in range(40):
        st = client.get("/api/train/status").json()
        final_state = st["state"]
        last_err = st["error"]
        if final_state != "running":
            break
        time.sleep(0.05)

    assert final_state == "error"
    assert last_err is not None and "FileNotFoundError" in last_err


def test_runtime_corrupt_files_and_config_validators(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        CuratorConfig(min_chars=200, max_chars=50)
    with pytest.raises(ValidationError):
        CuratorConfig(minhash_num_perm=64, minhash_bands=15)

    # Malformed JSONL line is skipped cleanly instead of crashing
    jsonl = tmp_path / "mixed.jsonl"
    jsonl.write_text('{"text": "valid line one"}\n{broken json\n{"text": "valid line two"}\n')
    assert list(iter_corpus_texts([jsonl])) == ["valid line one", "valid line two"]
    assert ingest_documents([jsonl]) == ["valid line one", "valid line two"]

    # Missing file raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        ingest_documents([tmp_path / "missing.txt"])

    # Corrupt PDF raises clean ValueError
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"not a real pdf")
    with pytest.raises(ValueError, match="PDF"):
        ingest_documents([bad_pdf])

    # Truncated GGUF raises ValueError
    tiny_gguf = tmp_path / "tiny.gguf"
    tiny_gguf.write_bytes(b"GGUF\x03")
    with pytest.raises(ValueError, match="Truncated"):
        inspect_gguf_header(tiny_gguf)


def test_runtime_device_and_hf_and_collector_guards(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            resolve_device("cuda")

    with pytest.raises(ValueError, match="missing required key"):
        import_hf_config({"model_type": "llama", "hidden_size": 128})

    with pytest.raises(FileNotFoundError, match="config.json"):
        import_hf_checkpoint(tmp_path, tmp_path / "out")

    # Collector security & input guards
    with pytest.raises(ValueError, match="Only http/https"):
        _http_get_bytes("file:///etc/passwd")

    with pytest.raises(ValueError, match="Invalid Wikipedia language"):
        collect_wikipedia(lang="en.evil.com/x#")

    with pytest.raises(ValueError, match="Invalid git target"):
        collect_git_repo("--upload-pack=evil")


def test_playground_detects_nan_logits(tmp_path: Path) -> None:
    ckpt = tmp_path / "nan_ckpt"
    ckpt.mkdir()
    spec = get_preset("llama-150m").model_copy(deep=True)
    spec.d_model = 64
    spec.vocab_size = 512
    spec.max_seq_len = 64
    spec.stages = spec.stages[:1]
    spec.stages[0].repeat = 1
    spec.stages[0].blocks[0].mixer.n_heads = 2  # type: ignore[union-attr]
    spec.stages[0].blocks[0].mixer.n_kv_heads = 2  # type: ignore[union-attr]
    spec.stages[0].blocks[0].mixer.head_dim = 32  # type: ignore[union-attr]
    spec.stages[0].blocks[0].ffn.intermediate_size = 128  # type: ignore[union-attr]
    spec.save_json(ckpt / "config.json")

    train_bpe_tokenizer(["hello world " * 40], ckpt, vocab_size=512)

    from mold_runtime.train import instantiate_model_from_spec

    model, _ = instantiate_model_from_spec(spec)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(float("nan"))
    save_model(model, str(ckpt / "model.safetensors"))

    with pytest.raises(RuntimeError, match="non-finite logits"):
        generate_with_logprobs(ckpt, prompt="hello", max_new_tokens=4, device_pref="cpu")


def test_cli_friendly_errors_without_traceback(tmp_path: Path) -> None:
    bad_arch = tmp_path / "broken.json"
    bad_arch.write_text("{invalid", encoding="utf-8")

    res_analyze = runner.invoke(cli_app, ["analyze", str(bad_arch)])
    assert res_analyze.exit_code == 1
    assert "Error:" in res_analyze.output

    res_gen = runner.invoke(cli_app, ["generate", str(tmp_path / "no_ckpt")])
    assert res_gen.exit_code == 1
    assert "Error:" in res_gen.output

    res_eval = runner.invoke(cli_app, ["eval", str(tmp_path / "no_ckpt")])
    assert res_eval.exit_code == 1
    assert "Error:" in res_eval.output

    # Port-in-use detection in `mold studio`
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        busy_port = srv.getsockname()[1]
        res_studio = runner.invoke(
            cli_app, ["studio", "--no-open", "--host", "127.0.0.1", "--port", str(busy_port)]
        )
        assert res_studio.exit_code == 1
        assert "Cannot bind" in res_studio.output
