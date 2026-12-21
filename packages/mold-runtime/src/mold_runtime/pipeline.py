"""End-to-end From-Scratch Build Pipeline & Declarative `mold.yaml` Stage Executor."""

from __future__ import annotations

import glob
import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from mold_core.ir import (
    ArchitectureSpec,
    DataPrepStageConfig,
    DpoStageConfig,
    ExportStageConfig,
    GrpoStageConfig,
    MoldProjectSpec,
    PretrainStageConfig,
    SftStageConfig,
    TokenizerStageConfig,
)
from mold_runtime.curator import ingest_documents
from mold_runtime.data import (
    DEFAULT_SHARD_SIZE_TOKENS,
    ShardManifest,
    build_memmap_shards,
    get_sample_corpus,
)
from mold_runtime.export import ExportArtifact, export_gguf, export_safetensors_bundle
from mold_runtime.lora import LoraConfig
from mold_runtime.mlx_backend import run_mlx_pretrain
from mold_runtime.posttrain import (
    DpoExample,
    GrpoPrompt,
    PostTrainResult,
    SftExample,
    run_dpo,
    run_grpo,
    run_sft,
)
from mold_runtime.pretrained import import_hf_checkpoint
from mold_runtime.tokenizer import (
    MIN_BPE_VOCAB_SIZE,
    TokenizerManifest,
    iter_corpus_texts,
    load_tokenizer,
    train_bpe_tokenizer,
)
from mold_runtime.train import PretrainRunConfig, TrainRunResult, TrainStepEvent, run_pretrain


class BuildResult(BaseModel):
    work_dir: str
    tokenizer: TokenizerManifest
    shards: ShardManifest
    training: TrainRunResult
    exports: list[ExportArtifact]


class ProjectPipelineResult(BaseModel):
    project: str
    work_dir: str
    executed_stages: list[str] = Field(default_factory=list)
    active_checkpoint: str | None = None
    tokenizer: TokenizerManifest | None = None
    shards: ShardManifest | None = None
    pretrain: TrainRunResult | None = None
    posttrain_results: list[PostTrainResult] = Field(default_factory=list)
    exports: list[ExportArtifact] = Field(default_factory=list)


def run_e2e_build(
    spec: ArchitectureSpec,
    work_dir: str | Path,
    corpus_paths: list[Path] | None = None,
    vocab_size: int | None = None,
    train_config: PretrainRunConfig | None = None,
    backend: Literal["pytorch_local", "mlx_local"] = "pytorch_local",
    export_gguf_dtype: Literal["f16", "f32", "q8_0"] | None = "f16",
    shard_size_tokens: int = DEFAULT_SHARD_SIZE_TOKENS,
    on_step: Callable[[TrainStepEvent], None] | None = None,
    stop_event: threading.Event | None = None,
) -> BuildResult:
    """Run a complete from-scratch LLM build in `work_dir`."""
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)

    target_vocab = vocab_size if vocab_size is not None else min(spec.vocab_size, 4096)
    if target_vocab < MIN_BPE_VOCAB_SIZE:
        raise ValueError(
            f"Target vocab_size ({target_vocab}) must be >= {MIN_BPE_VOCAB_SIZE} "
            "for Byte-Level BPE."
        )
    if target_vocab > spec.vocab_size:
        spec = spec.model_copy(deep=True)
        spec.vocab_size = target_vocab

    tok_dir = root / "tokenizer"
    tok_iter = iter_corpus_texts(corpus_paths) if corpus_paths else get_sample_corpus(repeat=40)
    tokenizer, tok_manifest = train_bpe_tokenizer(tok_iter, tok_dir, vocab_size=target_vocab)
    if tok_manifest.actual_vocab_size > spec.vocab_size:
        spec = spec.model_copy(deep=True)
        spec.vocab_size = tok_manifest.actual_vocab_size

    shard_dir = root / "shards"
    shard_iter = iter_corpus_texts(corpus_paths) if corpus_paths else get_sample_corpus(repeat=40)
    shard_manifest = build_memmap_shards(
        shard_iter, tokenizer, shard_dir, shard_size_tokens=shard_size_tokens
    )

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
    if export_gguf_dtype in ("f16", "f32", "q8_0"):
        exports.append(
            export_gguf(
                train_result.checkpoint_dir,
                export_dir / f"{spec.name}-{export_gguf_dtype}.gguf",
                dtype=export_gguf_dtype,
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


def _resolve_stage_output(out_root: Path, output_rel: str) -> Path:
    rel_path = Path(output_rel)
    if rel_path.is_absolute():
        raise ValueError(f"Stage output path must be relative to work_dir, got '{output_rel}'.")
    resolved = (out_root / rel_path).resolve()
    if not resolved.is_relative_to(out_root):
        raise ValueError(f"Stage output path escapes work_dir: '{output_rel}'.")
    return resolved


def _resolve_glob_texts(
    base_dir: Path, pattern: str, *, use_sample_corpus: bool = False
) -> list[str]:
    pat_path = Path(pattern)
    search_pat = str(pat_path if pat_path.is_absolute() else (base_dir / pattern))
    matched = [Path(p) for p in sorted(glob.glob(search_pat)) if Path(p).is_file()]
    if matched:
        return ingest_documents(matched)
    if use_sample_corpus:
        return get_sample_corpus(repeat=40)
    raise FileNotFoundError(
        f"No input corpus files matched '{pattern}' under '{base_dir}'. "
        "Add dataset files or pass `use_sample_corpus=True` (--use-sample-corpus)."
    )


def _load_jsonl_models(
    path: Path, model_cls: type[BaseModel], *, use_sample_corpus: bool = False, stage_name: str = ""
) -> list | None:
    if not path.is_file():
        if use_sample_corpus:
            return None
        raise FileNotFoundError(
            f"Post-training dataset not found for stage '{stage_name}': {path}. "
            "Create the JSONL dataset or pass `use_sample_corpus=True` (--use-sample-corpus)."
        )
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(model_cls.model_validate(json.loads(line)))
    if not out:
        raise ValueError(f"Post-training dataset is empty for stage '{stage_name}': {path}")
    return out


def run_project_pipeline(
    project_yaml: str | Path,
    work_dir: str | Path | None = None,
    *,
    max_steps_override: int | None = None,
    use_sample_corpus: bool = False,
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto",
    on_step: Callable[[TrainStepEvent], None] | None = None,
) -> ProjectPipelineResult:
    """Execute every declarative stage declared in a `mold.yaml` project file."""
    yaml_path = Path(project_yaml).resolve()
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Project file not found: {yaml_path}")
    project_root = yaml_path.parent
    project = MoldProjectSpec.from_yaml_file(yaml_path)

    out_root = Path(work_dir).resolve() if work_dir is not None else (project_root / ".mold_runs")
    out_root.mkdir(parents=True, exist_ok=True)

    active_checkpoint: Path | None = None
    spec: ArchitectureSpec
    if project.model.source == "pretrained":
        if not project.model.pretrained_uri:
            raise ValueError(
                "`model.pretrained_uri` is required when `model.source == 'pretrained'`."
            )
        imp = import_hf_checkpoint(project.model.pretrained_uri, out_root / "imported")
        active_checkpoint = Path(imp.checkpoint_dir)
        spec = ArchitectureSpec.from_json_file(active_checkpoint / "config.json")
    else:
        arch_path = (project_root / project.model.arch).resolve()
        spec = ArchitectureSpec.from_json_file(arch_path)

    executed: list[str] = []
    tok_dir: Path | None = active_checkpoint if active_checkpoint else None
    shard_dir: Path | None = None
    seq_len = spec.max_seq_len

    tok_manifest: TokenizerManifest | None = None
    shard_manifest: ShardManifest | None = None
    pretrain_res: TrainRunResult | None = None
    post_results: list[PostTrainResult] = []
    exports: list[ExportArtifact] = []

    for idx, stage in enumerate(project.pipeline):
        if isinstance(stage, TokenizerStageConfig):
            texts = _resolve_glob_texts(
                project_root, stage.input, use_sample_corpus=use_sample_corpus
            )
            target_dir = _resolve_stage_output(out_root, stage.output)
            _, tok_manifest = train_bpe_tokenizer(texts, target_dir, vocab_size=stage.vocab_size)
            tok_dir = target_dir
            if tok_manifest.actual_vocab_size > spec.vocab_size:
                spec = spec.model_copy(deep=True)
                spec.vocab_size = tok_manifest.actual_vocab_size
            executed.append(stage.stage)

        elif isinstance(stage, DataPrepStageConfig):
            if tok_dir is None:
                raise ValueError("`data_prep` stage requires an earlier `tokenizer_train` stage.")
            texts = _resolve_glob_texts(
                project_root, stage.input, use_sample_corpus=use_sample_corpus
            )
            tok = load_tokenizer(tok_dir)
            target_dir = _resolve_stage_output(out_root, stage.output)
            shard_manifest = build_memmap_shards(texts, tok, target_dir)
            shard_dir = target_dir
            seq_len = min(stage.seq_len, spec.max_seq_len)
            executed.append(stage.stage)

        elif isinstance(stage, PretrainStageConfig):
            if tok_dir is None or shard_dir is None:
                raise ValueError(
                    "`pretrain` stage requires earlier `tokenizer_train` and `data_prep` stages."
                )
            tok_per_step = max(1, stage.micro_batch_size * seq_len * stage.grad_accum_steps)
            steps = (
                max_steps_override
                if max_steps_override is not None
                else max(1, stage.max_tokens // tok_per_step)
            )
            if use_sample_corpus and max_steps_override is None and steps > 500:
                raise ValueError(
                    f"Refusing to run {steps:,} steps on the tiny built-in sample corpus. "
                    "Pass `--max-steps` (max_steps_override) explicitly when using sample corpus."
                )
            cfg = PretrainRunConfig(
                run_name=project.project,
                output_dir=str(out_root / f"stage_{idx}_pretrain"),
                device=device,
                precision=stage.precision,
                max_steps=steps,
                seq_len=seq_len,
                micro_batch_size=stage.micro_batch_size,
                grad_accum_steps=stage.grad_accum_steps,
                lr=stage.lr,
                lr_schedule=stage.lr_schedule,
                eval_interval=min(stage.eval_interval, steps),
                checkpoint_interval=min(stage.checkpoint_interval, steps),
            )
            if stage.backend == "mlx_local":
                pretrain_res = run_mlx_pretrain(spec, shard_dir, tok_dir, cfg, on_step=on_step)
            else:
                pretrain_res = run_pretrain(spec, shard_dir, tok_dir, cfg, on_step=on_step)
            active_checkpoint = Path(pretrain_res.checkpoint_dir)
            executed.append(stage.stage)

        elif isinstance(stage, (SftStageConfig, DpoStageConfig, GrpoStageConfig)):
            if active_checkpoint is None:
                raise ValueError(
                    f"`{stage.stage}` stage requires a checkpoint from `pretrain` or `pretrained`."
                )
            lora_cfg = (
                LoraConfig(
                    rank=stage.lora.rank,
                    alpha=stage.lora.alpha,
                    dropout=stage.lora.dropout,
                    target_modules=tuple(stage.lora.target_modules),
                )
                if stage.lora.enabled
                else None
            )
            ds_path = (project_root / stage.dataset).resolve()
            stage_out = out_root / f"stage_{idx}_{stage.stage}"
            steps = max_steps_override if max_steps_override is not None else stage.max_steps
            if isinstance(stage, SftStageConfig):
                ex_sft = _load_jsonl_models(
                    ds_path, SftExample, use_sample_corpus=use_sample_corpus, stage_name="sft"
                )
                pt = run_sft(
                    active_checkpoint,
                    stage_out,
                    examples=ex_sft,
                    max_steps=steps,
                    lr=stage.lr,
                    lora=lora_cfg,
                    device_pref=device,
                )
            elif isinstance(stage, DpoStageConfig):
                ex_dpo = _load_jsonl_models(
                    ds_path, DpoExample, use_sample_corpus=use_sample_corpus, stage_name="dpo"
                )
                pt = run_dpo(
                    active_checkpoint,
                    stage_out,
                    examples=ex_dpo,
                    beta=stage.beta,
                    max_steps=steps,
                    lr=stage.lr,
                    lora=lora_cfg,
                    device_pref=device,
                )
            else:
                ex_grpo = _load_jsonl_models(
                    ds_path, GrpoPrompt, use_sample_corpus=use_sample_corpus, stage_name="grpo"
                )
                pt = run_grpo(
                    active_checkpoint,
                    stage_out,
                    prompts=ex_grpo,
                    group_size=stage.group_size,
                    kl_coef=stage.kl_coef,
                    clip_eps=stage.clip_eps,
                    max_steps=steps,
                    lr=stage.lr,
                    lora=lora_cfg,
                    device_pref=device,
                )
            post_results.append(pt)
            active_checkpoint = Path(pt.checkpoint_dir)
            executed.append(stage.stage)

        elif isinstance(stage, ExportStageConfig):
            if active_checkpoint is None:
                raise ValueError("`export` stage requires an active checkpoint.")
            exp_root = _resolve_stage_output(out_root, stage.output)
            for tgt in stage.targets:
                if tgt == "safetensors":
                    exports.append(
                        export_safetensors_bundle(active_checkpoint, exp_root / "safetensors")
                    )
                else:
                    dtype_key: Literal["f16", "f32", "q8_0"] = tgt.removeprefix("gguf_")  # type: ignore[assignment]
                    exports.append(
                        export_gguf(
                            active_checkpoint,
                            exp_root / f"{spec.name}-{dtype_key}.gguf",
                            dtype=dtype_key,
                        )
                    )
            executed.append(stage.stage)

    return ProjectPipelineResult(
        project=project.project,
        work_dir=str(out_root),
        executed_stages=executed,
        active_checkpoint=str(active_checkpoint.resolve()) if active_checkpoint else None,
        tokenizer=tok_manifest,
        shards=shard_manifest,
        pretrain=pretrain_res,
        posttrain_results=post_results,
        exports=exports,
    )
