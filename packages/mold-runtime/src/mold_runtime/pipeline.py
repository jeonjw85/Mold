"""End-to-end From-Scratch Build Pipeline (`tokenizer -> data_prep -> pretrain -> export`)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from mold_core.ir import ArchitectureSpec
from mold_runtime.data import ShardManifest, build_memmap_shards, get_sample_corpus
from mold_runtime.export import ExportArtifact, export_gguf, export_safetensors_bundle
from mold_runtime.mlx_backend import run_mlx_pretrain
from mold_runtime.tokenizer import TokenizerManifest, iter_corpus_texts, train_bpe_tokenizer
from mold_runtime.train import PretrainRunConfig, TrainRunResult, TrainStepEvent, run_pretrain


class BuildResult(BaseModel):
    work_dir: str
    tokenizer: TokenizerManifest
    shards: ShardManifest
    training: TrainRunResult
    exports: list[ExportArtifact]


def run_e2e_build(
    spec: ArchitectureSpec,
    work_dir: str | Path,
    corpus_paths: list[Path] | None = None,
    vocab_size: int | None = None,
    train_config: PretrainRunConfig | None = None,
    backend: Literal["pytorch_local", "mlx_local"] = "pytorch_local",
    export_gguf_dtype: str | None = "f16",
    on_step: Callable[[TrainStepEvent], None] | None = None,
    stop_event: threading.Event | None = None,
) -> BuildResult:
    """Run a complete from-scratch LLM build in `work_dir`."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)

    target_vocab = vocab_size or min(spec.vocab_size, 4096)
    if target_vocab > spec.vocab_size:
        spec = spec.model_copy(deep=True)
        spec.vocab_size = target_vocab

    texts = (
        list(iter_corpus_texts(corpus_paths))
        if corpus_paths
        else get_sample_corpus(repeat=40)
    )

    tok_dir = root / "tokenizer"
    tokenizer, tok_manifest = train_bpe_tokenizer(texts, tok_dir, vocab_size=target_vocab)

    shard_dir = root / "shards"
    shard_manifest = build_memmap_shards(texts, tokenizer, shard_dir)

    cfg = (train_config or PretrainRunConfig()).model_copy(
        update={"output_dir": str(root / "run")}
    )
    if backend == "mlx_local":
        train_result = run_mlx_pretrain(
            spec=spec,
            shard_dir=shard_dir,
            tokenizer_path_or_dir=tok_dir,
            config=cfg,
            on_step=on_step,
            stop_event=stop_event,
        )
    else:
        train_result = run_pretrain(
            spec=spec,
            shard_dir=shard_dir,
            tokenizer_path_or_dir=tok_dir,
            config=cfg,
            on_step=on_step,
            stop_event=stop_event,
        )

    export_dir = root / "export"
    exports: list[ExportArtifact] = [
        export_safetensors_bundle(train_result.checkpoint_dir, export_dir / "safetensors")
    ]
    if export_gguf_dtype in ("f16", "f32"):
        exports.append(
            export_gguf(
                train_result.checkpoint_dir,
                export_dir / f"{spec.name}-{export_gguf_dtype}.gguf",
                dtype=export_gguf_dtype,  # type: ignore[arg-type]
            )
        )

    result = BuildResult(
        work_dir=str(root.resolve()),
        tokenizer=tok_manifest,
        shards=shard_manifest,
        training=train_result,
        exports=exports,
    )
    (root / "build_manifest.json").write_text(
        result.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return result
