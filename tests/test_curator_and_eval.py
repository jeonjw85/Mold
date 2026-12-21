"""Tests for Data Curator (Parquet/PDF ingest, quality filter, PII, MinHash LSH) & Eval Suite."""

from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi.testclient import TestClient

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
    CuratorConfig,
    PretrainRunConfig,
    compare_checkpoints,
    curate_documents,
    evaluate_checkpoint,
    ingest_documents,
    run_e2e_build,
)
from mold_server import create_app


def _write_minimal_pdf(path: Path, text: str) -> None:
    """Write a valid single-page PDF 1.4 document containing plain ASCII text."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
        + stream
        + b"\nendstream\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    path.write_bytes(out)


def test_parquet_pdf_ingest_pii_and_minhash_dedup(tmp_path: Path) -> None:
    # 1. Parquet + PDF multi-format ingest
    pq_path = tmp_path / "corpus.parquet"
    pq.write_table(
        pa.table(
            {
                "text": [
                    "Transformers process sequences via causal self-attention and RMSNorm layers.",
                    "Contact alice@example.com or 010-1234-5678 from 192.168.0.1 about Korean LLM.",
                    "short",  # dropped: length
                    "1234567890 !!! ??? ### @@@ 999888777666555",  # dropped: low alpha ratio
                    "spam line\nspam line\nspam line\nspam line\nspam line",  # dropped: dup lines
                    "Transformers process sequences via causal self-attention and RMSNorm layers.",
                    # Near-duplicate (1 word changed -> should be caught by MinHash LSH!)
                    "Transformers process sequences via causal self-attention and RMSNorm blocks.",
                    "생성형 모델 사전학습 품질은 데이터 중복 제거와 필터링에서 크게 좌우된다.",
                ]
            }
        ),
        pq_path,
    )

    pdf_path = tmp_path / "paper.pdf"
    _write_minimal_pdf(
        pdf_path,
        "Multi-Head Latent Attention compresses keys and values into a compact latent vector.",
    )

    raw_docs = ingest_documents([pq_path, pdf_path])
    assert len(raw_docs) == 9

    out_pq = tmp_path / "cleaned.parquet"
    kept, report = curate_documents(
        raw_docs,
        config=CuratorConfig(min_chars=25, mask_pii=True, exact_dedup=True, near_dedup=True),
        output_path=out_pq,
    )

    assert report.input_docs == 9
    assert report.dropped_length == 1
    assert report.dropped_quality == 2
    assert report.dropped_exact_dup == 1
    assert report.dropped_near_dup == 1
    assert report.kept_docs == 4
    assert report.pii_redactions == 3  # email + phone + IPv4
    assert report.output_format == "parquet"
    assert out_pq.is_file()

    # Verify PII was cleanly redacted & Parquet output round-trips
    pii_doc = next(d for d in kept if "Korean LLM" in d)
    assert "<EMAIL>" in pii_doc and "<PHONE>" in pii_doc and "<IP>" in pii_doc
    assert "alice@example.com" not in pii_doc
    assert len(pq.read_table(out_pq)["text"].to_pylist()) == 4


def test_eval_perplexity_mcq_regression_and_api(tmp_path: Path) -> None:
    spec = ArchitectureSpec(
        name="eval-tiny",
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

    early = run_e2e_build(
        spec=spec,
        work_dir=tmp_path / "early",
        vocab_size=512,
        train_config=PretrainRunConfig(
            device="cpu", max_steps=1, seq_len=32, micro_batch_size=4, sample_tokens=0
        ),
        export_gguf_dtype=None,
    )
    trained = run_e2e_build(
        spec=spec,
        work_dir=tmp_path / "trained",
        vocab_size=512,
        train_config=PretrainRunConfig(
            device="cpu", max_steps=20, seq_len=32, micro_batch_size=4, lr=3e-3, sample_tokens=0
        ),
        export_gguf_dtype=None,
    )

    rep = evaluate_checkpoint(trained.training.checkpoint_dir, device_pref="cpu")
    assert rep.perplexity > 1.0
    assert rep.bits_per_byte > 0.0
    assert rep.mcq_total == 4

    diff = compare_checkpoints(
        early.training.checkpoint_dir, trained.training.checkpoint_dir, device_pref="cpu"
    )
    assert diff.improved_perplexity is True
    assert diff.perplexity_delta < 0.0
    assert diff.bpb_delta < 0.0

    # Verify FastAPI /api/curate and /api/eval/* endpoints
    client = TestClient(create_app(runs_dir=tmp_path / "srv"))
    cur_res = client.post(
        "/api/curate",
        json={
            "documents": [
                "Transformers use causal self-attention with RoPE positional embeddings.",
                "Transformers use causal self-attention with RoPE positional embeddings.",
            ]
        },
    )
    assert cur_res.status_code == 200
    assert cur_res.json()["report"]["kept_docs"] == 1
    assert cur_res.json()["report"]["dropped_exact_dup"] == 1

    ev_res = client.post(
        "/api/eval/run",
        json={"checkpoint_dir": trained.training.checkpoint_dir, "device": "cpu"},
    )
    assert ev_res.status_code == 200
    assert ev_res.json()["mcq_total"] == 4
