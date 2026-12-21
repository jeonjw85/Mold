"""Tests for Automated Data Collector (HF Datasets, Wikipedia, arXiv, Git repo, robots-safe URL)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from mold_core import get_preset
from mold_runtime import (
    CollectRequest,
    collect_arxiv,
    collect_git_repo,
    collect_hf_dataset,
    collect_urls,
    collect_wikipedia,
    extract_html_text,
    list_collected_datasets,
    run_collection,
)
from mold_server import create_app


def test_html_extractor_strips_scripts_nav_and_footer() -> None:
    html = """
    <html>
      <head><style>.a { color: red; }</style><script>alert(1)</script></head>
      <body>
        <nav>Home | Pricing | Login</nav>
        <article>
          <h1>Transformer Architecture</h1>
          <p>Causal self-attention models autoregressive token sequences.</p>
        </article>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """
    text = extract_html_text(html)
    assert "Transformer Architecture" in text
    assert "Causal self-attention" in text
    assert "alert(1)" not in text
    assert "Pricing" not in text
    assert "Copyright" not in text


def test_collect_hf_wikipedia_arxiv_and_robots_urls_mocked() -> None:
    # 1. Hugging Face Datasets Server mock
    hf_payload = {
        "rows": [
            {"row": {"text": "Once upon a time, a tiny transformer learned to tell stories."}},
            {"row": {"text": "It trained locally on Apple Silicon with Metal acceleration."}},
        ]
    }
    with patch("mold_runtime.collector._http_get_json", return_value=hf_payload):
        docs = collect_hf_dataset("roneneldan/TinyStories", max_docs=2)
    assert len(docs) == 2 and "tiny transformer" in docs[0]

    # 2. Wikipedia Action API mock (search + extracts)
    wiki_responses = [
        {"query": {"search": [{"title": "트랜스포머"}]}},
        {
            "query": {
                "pages": {
                    "1": {
                        "title": "트랜스포머",
                        "extract": "트랜스포머는 어텐션 메커니즘에 기반한 딥러닝 아키텍처이다.",
                    }
                }
            }
        },
    ]
    with patch("mold_runtime.collector._http_get_json", side_effect=wiki_responses):
        wdocs = collect_wikipedia(lang="ko", query="트랜스포머", max_docs=5)
    assert len(wdocs) == 1 and "어텐션" in wdocs[0]

    # 3. arXiv Atom XML mock
    arxiv_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>DeepSeek-V2: Multi-Head Latent Attention</title>
        <summary>We compress KV caches into low-rank latent vectors.</summary>
      </entry>
    </feed>
    """
    with patch("mold_runtime.collector._http_get_bytes", return_value=arxiv_xml):
        adocs = collect_arxiv(query="cat:cs.CL", max_docs=5)
    assert len(adocs) == 1 and "Multi-Head Latent Attention" in adocs[0]

    # 4. robots.txt enforcement on URL collector
    def _fake_get(url: str, timeout: float = 15.0) -> bytes:
        if url.endswith("/robots.txt"):
            return b"User-agent: *\nDisallow: /private/\nAllow: /docs/\n"
        return (
            b"<html><body><main><p>Public documentation about LLM pretraining.</p></main></body>"
            b"</html>"
        )

    with patch("mold_runtime.collector._http_get_bytes", side_effect=_fake_get):
        udocs, skipped = collect_urls(
            ["https://example.org/docs/guide", "https://example.org/private/secret"],
            respect_robots=True,
        )
    assert len(udocs) == 1 and "Public documentation" in udocs[0]
    assert skipped == 1


def test_collect_local_git_repo_and_train_via_api(tmp_path: Path) -> None:
    # Collect real Python files from mold-core itself!
    mold_core_dir = Path(__file__).resolve().parents[1] / "packages" / "mold-core"
    docs, _ = collect_git_repo(str(mold_core_dir), extensions=[".py"], max_docs=20)
    assert len(docs) >= 5
    assert any(d.startswith("# File: ") for d in docs)

    # Full run_collection + curator -> saved dataset jsonl
    _, res = run_collection(
        CollectRequest(
            source="git_repo",
            name="mold-core-code",
            git_target=str(mold_core_dir),
            code_extensions=[".py"],
            max_docs=15,
            run_curator=True,
        ),
        datasets_dir=tmp_path / "datasets",
    )
    assert res.kept_docs >= 5
    assert res.dataset_path is not None and Path(res.dataset_path).is_file()
    assert len(list_collected_datasets(tmp_path / "datasets")) == 1

    # End-to-end API flow: collect -> list datasets -> pretrain directly on collected dataset!
    client = TestClient(create_app(runs_dir=tmp_path / "srv_runs"))
    presets = client.get("/api/collect/presets").json()
    assert any(p["id"] == "tinystories" for p in presets)
    assert any(p["id"] == "ko-wikipedia" for p in presets)

    col_res = client.post(
        "/api/collect/run",
        json={
            "source": "git_repo",
            "name": "code-corpus",
            "git_target": str(mold_core_dir),
            "code_extensions": [".py"],
            "max_docs": 12,
            "run_curator": True,
        },
    )
    assert col_res.status_code == 200
    ds_path = col_res.json()["dataset_path"]

    ds_list = client.get("/api/datasets").json()
    assert any(d["path"] == ds_path for d in ds_list)

    spec = get_preset("llama-150m")
    start = client.post(
        "/api/train/start",
        json={
            "spec": json.loads(spec.to_json()),
            "run_name": "train-on-collected",
            "max_steps": 4,
            "seq_len": 32,
            "micro_batch_size": 2,
            "vocab_size": 512,
            "dataset_path": ds_path,
            "smoke_scale": True,
            "device": "cpu",
            "export_gguf": False,
        },
    )
    assert start.status_code == 200
    status = start.json()
    deadline = time.time() + 25.0
    while status["state"] == "running" and time.time() < deadline:
        time.sleep(0.1)
        status = client.get("/api/train/status").json()
    assert status["state"] == "completed", status
