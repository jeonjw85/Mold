"""FastAPI endpoints for Tokenizer Lab, Background Pretrain Workbench, Export, and Playground."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError

from mold_core.ir import (
    ArchitectureSpec,
    AttentionMixer,
    DenseFfn,
    MlaMixer,
    MoEFfn,
    SsmMixer,
)
from mold_runtime import (
    HF_DATASET_PRESETS,
    CollectRequest,
    CollectResult,
    CuratorConfig,
    CuratorReport,
    EvalReport,
    ExportArtifact,
    GenerationResult,
    HfDatasetPreset,
    LoraConfig,
    PostTrainResult,
    PretrainedImportResult,
    PretrainRunConfig,
    RegressionComparison,
    TokenizeInspection,
    TokenizerManifest,
    TrainStepEvent,
    compare_checkpoints,
    curate_documents,
    evaluate_checkpoint,
    export_gguf,
    export_safetensors_bundle,
    generate_with_logprobs,
    get_sample_corpus,
    import_hf_checkpoint,
    inspect_tokenization,
    iter_corpus_texts,
    list_checkpoints,
    list_collected_datasets,
    load_tokenizer,
    run_collection,
    run_dpo,
    run_e2e_build,
    run_grpo,
    run_sft,
    train_bpe_tokenizer,
)


class TokenizerTrainRequest(BaseModel):
    vocab_size: int = Field(default=1024, ge=260, le=65536)
    corpus_text: str | None = None
    dataset_path: str | None = None
    use_sample_corpus: bool = True


class TokenizerTrainResponse(BaseModel):
    manifest: TokenizerManifest
    samples: list[TokenizeInspection]


class TokenizerInspectRequest(BaseModel):
    text: str
    tokenizer_path: str | None = None


class TrainStartRequest(BaseModel):
    spec: ArchitectureSpec
    run_name: str = "studio-run"
    max_steps: int = Field(default=40, ge=1, le=10000)
    seq_len: int = Field(default=64, ge=8, le=4096)
    micro_batch_size: int = Field(default=4, ge=1, le=64)
    lr: float = Field(default=2e-3, gt=0)
    lr_schedule: Literal["wsd", "cosine", "constant"] = "wsd"
    backend: Literal["pytorch_local", "mlx_local"] = "pytorch_local"
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    vocab_size: int = Field(default=1024, ge=260, le=65536)
    corpus_text: str | None = None
    dataset_path: str | None = None
    use_sample_corpus: bool = True
    smoke_scale: bool = True
    export_gguf: bool = True


class TrainJobStatus(BaseModel):
    state: Literal["idle", "running", "completed", "stopped", "error"] = "idle"
    run_id: str | None = None
    run_name: str | None = None
    architecture_name: str | None = None
    smoke_scaled: bool = False
    device: str | None = None
    precision: str | None = None
    total_params: int | None = None
    step: int = 0
    max_steps: int = 0
    metrics: list[TrainStepEvent] = Field(default_factory=list)
    checkpoint_dir: str | None = None
    exports: list[ExportArtifact] = Field(default_factory=list)
    error: str | None = None


class PlaygroundGenerateRequest(BaseModel):
    checkpoint_dir: str
    prompt: str = "Transformers "
    max_new_tokens: int = Field(default=32, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    top_k: int = Field(default=20, ge=0, le=200)


class ExportRequest(BaseModel):
    checkpoint_dir: str
    format: Literal["safetensors", "gguf_f16", "gguf_f32", "gguf_q8_0"] = "gguf_f16"


class ImportHfRequest(BaseModel):
    source: str
    name: str | None = None


class PostTrainRequest(BaseModel):
    checkpoint_dir: str
    method: Literal["sft", "dpo", "grpo"] = "sft"
    max_steps: int = Field(default=15, ge=1, le=2000)
    lr: float = Field(default=3e-4, gt=0)
    lora_rank: int = Field(default=8, ge=0, le=256)
    lora_alpha: float = Field(default=16.0, gt=0)
    beta: float = Field(default=0.1, gt=0)
    group_size: int = Field(default=4, ge=2, le=16)
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"


class CurateRequest(BaseModel):
    documents: list[str]
    config: CuratorConfig = Field(default_factory=CuratorConfig)


class CurateResponse(BaseModel):
    report: CuratorReport
    documents: list[str]


class EvalRunRequest(BaseModel):
    checkpoint_dir: str
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"


class EvalCompareRequest(BaseModel):
    base_checkpoint: str
    candidate_checkpoint: str
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"


DEFAULT_INSPECT_SAMPLES = [
    "Transformers process token sequences with causal self-attention.",
    "생성형 LLM은 이전 토큰 문맥으로 다음 토큰의 확률 분포를 예측한다.",
    "def rms_norm(x, weight, eps=1e-6):\n    return x * weight",
]


def _scale_spec_for_smoke(spec: ArchitectureSpec, vocab_size: int) -> ArchitectureSpec:
    """Create a compact local-runnable twin preserving exact mixer/FFN/norm/pos types."""
    tiny = spec.model_copy(deep=True)
    orig_d_model = max(1, spec.d_model)
    tiny.d_model = 128
    if tiny.embed_scale is not None:
        tiny.embed_scale = spec.embed_scale * math.sqrt(tiny.d_model / orig_d_model)
    tiny.vocab_size = max(vocab_size, 512)
    tiny.max_seq_len = min(spec.max_seq_len, 256)

    for stage in tiny.stages:
        stage.repeat = min(stage.repeat, 2)
        for block in stage.blocks:
            mixer = block.mixer
            if isinstance(mixer, AttentionMixer):
                mixer.n_heads = 4
                mixer.n_kv_heads = 2 if mixer.n_kv_heads < mixer.n_heads else 4
                mixer.head_dim = 32
                if mixer.sliding_window is not None:
                    mixer.sliding_window = min(mixer.sliding_window, 64)
            elif isinstance(mixer, MlaMixer):
                mixer.n_heads = 4
                mixer.kv_lora_rank = 32
                mixer.q_lora_rank = 48 if mixer.q_lora_rank is not None else None
                mixer.qk_nope_head_dim = 24
                mixer.qk_rope_head_dim = 8
                mixer.v_head_dim = 32
            elif isinstance(mixer, SsmMixer):
                mixer.expand = 2
                mixer.d_state = 8
                mixer.d_conv = 4
                mixer.dt_rank = 8

            ffn = block.ffn
            if isinstance(ffn, DenseFfn):
                ffn.intermediate_size = 256
            elif isinstance(ffn, MoEFfn):
                ffn.intermediate_size = 128
                ffn.num_experts = min(ffn.num_experts, 4)
                ffn.top_k = min(ffn.top_k, ffn.num_experts)
                ffn.num_shared_experts = min(ffn.num_shared_experts, 1)
                ffn.shared_intermediate_size = 128
    return tiny


def _safe_slug(name: str, fallback: str = "studio-run") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return cleaned or fallback


def _unique_tag() -> str:
    return f"{int(time.time())}_{uuid.uuid4().hex[:6]}"


def _require_checkpoint(path_str: str, *, require_tokenizer: bool = True) -> Path:
    ckpt = Path(path_str)
    required = ("model.safetensors", "config.json")
    if require_tokenizer:
        required = (*required, "tokenizer.json")
    for fname in required:
        if not (ckpt / fname).is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Checkpoint missing '{fname}': {ckpt}",
            )
    return ckpt


def _parse_corpus_docs(corpus_text: str | None, use_sample: bool) -> list[str]:
    docs: list[str] = []
    if corpus_text and corpus_text.strip():
        chunks = [c.strip() for c in corpus_text.split("\n\n") if c.strip()]
        # Repeat short user snippets so BPE & train/val sharding always have enough tokens
        repeat = max(1, 20 // max(1, len(chunks)))
        docs.extend(chunks * repeat)
    if use_sample or not docs:
        docs.extend(get_sample_corpus(repeat=30))
    return docs


class RuntimeManager:
    """Thread-safe coordinator for Studio Tokenizer Lab and Background Pretraining."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir.resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._stop_event: threading.Event | None = None
        self._worker: threading.Thread | None = None
        self._status = TrainJobStatus()

    @property
    def default_tokenizer_dir(self) -> Path:
        return self.runs_dir / "tokenizer"

    @property
    def datasets_dir(self) -> Path:
        return self.runs_dir / "datasets"

    def get_tokenizer_manifest(self) -> TokenizerManifest | None:
        mpath = self.default_tokenizer_dir / "manifest.json"
        if not mpath.is_file():
            return None
        try:
            return TokenizerManifest.model_validate(json.loads(mpath.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, ValidationError):
            return None

    def get_status(self) -> TrainJobStatus:
        with self._lock:
            return self._status.model_copy(deep=True)

    def start_training(self, req: TrainStartRequest) -> TrainJobStatus:
        with self._lock:
            if self._status.state == "running":
                raise HTTPException(
                    status_code=409,
                    detail="A training job is already running. Stop it before starting a new run.",
                )

            safe_name = _safe_slug(req.run_name)
            run_id = f"{safe_name}_{_unique_tag()}"
            stop_ev = threading.Event()
            self._stop_event = stop_ev

            effective_spec = (
                _scale_spec_for_smoke(req.spec, req.vocab_size)
                if req.smoke_scale
                else req.spec.model_copy(deep=True)
            )
            if not req.smoke_scale and req.vocab_size > effective_spec.vocab_size:
                effective_spec.vocab_size = req.vocab_size

            self._status = TrainJobStatus(
                state="running",
                run_id=run_id,
                run_name=safe_name,
                architecture_name=effective_spec.name,
                smoke_scaled=req.smoke_scale,
                step=0,
                max_steps=req.max_steps,
                metrics=[],
            )

        def _worker_fn() -> None:
            def _on_step(ev: TrainStepEvent) -> None:
                with self._lock:
                    self._status.step = ev.step
                    self._status.metrics.append(ev)

            try:
                work_dir = (self.runs_dir / run_id).resolve()
                if not work_dir.is_relative_to(self.runs_dir):
                    raise ValueError(f"Invalid run directory path for '{run_id}'.")
                work_dir.mkdir(parents=True, exist_ok=True)

                corpus_paths: list[Path] = []
                if req.dataset_path and req.dataset_path.strip():
                    ds_path = Path(req.dataset_path.strip())
                    if not ds_path.is_file():
                        raise FileNotFoundError(f"Selected dataset not found: {ds_path}")
                    corpus_paths.append(ds_path)
                    if req.corpus_text and req.corpus_text.strip():
                        extra_file = work_dir / "extra_corpus.txt"
                        extra_file.write_text(req.corpus_text.strip(), encoding="utf-8")
                        corpus_paths.append(extra_file)
                else:
                    corpus_docs = _parse_corpus_docs(req.corpus_text, req.use_sample_corpus)
                    corpus_file = work_dir / "corpus.txt"
                    corpus_file.write_text("\n\n".join(corpus_docs), encoding="utf-8")
                    corpus_paths = [corpus_file]

                cfg = PretrainRunConfig(
                    run_name=safe_name,
                    max_steps=req.max_steps,
                    seq_len=req.seq_len,
                    micro_batch_size=req.micro_batch_size,
                    lr=req.lr,
                    lr_schedule=req.lr_schedule,
                    device=req.device,
                    precision=req.precision,
                    warmup_steps=max(1, min(10, req.max_steps // 5)),
                    eval_interval=max(1, req.max_steps // 5),
                    eval_batches=2,
                    checkpoint_interval=max(1, req.max_steps // 2),
                    sample_tokens=20,
                )
                res = run_e2e_build(
                    spec=effective_spec,
                    work_dir=work_dir,
                    corpus_paths=corpus_paths,
                    vocab_size=req.vocab_size,
                    train_config=cfg,
                    backend=req.backend,
                    export_gguf_dtype="f16" if req.export_gguf else None,
                    on_step=_on_step,
                    stop_event=stop_ev,
                )
                with self._lock:
                    self._status.state = "stopped" if res.training.stopped_early else "completed"
                    self._status.device = res.training.device
                    self._status.precision = res.training.precision
                    self._status.total_params = res.training.total_params
                    self._status.step = res.training.steps_completed
                    self._status.checkpoint_dir = res.training.checkpoint_dir
                    self._status.exports = res.exports
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    self._status.state = "error"
                    self._status.error = f"{type(exc).__name__}: {exc}"

        worker = threading.Thread(target=_worker_fn, name=f"mold-train-{run_id}", daemon=True)
        self._worker = worker
        worker.start()
        return self.get_status()

    def stop_training(self) -> TrainJobStatus:
        with self._lock:
            if self._stop_event is not None:
                self._stop_event.set()
            return self._status.model_copy(deep=True)


def register_runtime_routes(app: FastAPI, runs_dir: Path) -> RuntimeManager:
    manager = RuntimeManager(runs_dir)

    @app.get("/api/tokenizer/status")
    def api_tokenizer_status() -> dict[str, Any]:
        manifest = manager.get_tokenizer_manifest()
        return {"trained": manifest is not None, "manifest": manifest}

    @app.post("/api/tokenizer/train", response_model=TokenizerTrainResponse)
    def api_tokenizer_train(req: TokenizerTrainRequest) -> TokenizerTrainResponse:
        if req.dataset_path and req.dataset_path.strip():
            ds_path = Path(req.dataset_path.strip())
            if not ds_path.is_file():
                raise HTTPException(status_code=404, detail=f"Dataset not found: {ds_path}")
            docs = list(iter_corpus_texts([ds_path]))
        else:
            docs = _parse_corpus_docs(req.corpus_text, req.use_sample_corpus)
        if not docs:
            raise HTTPException(status_code=400, detail="Corpus is empty; cannot train tokenizer.")
        tok, manifest = train_bpe_tokenizer(
            docs, manager.default_tokenizer_dir, vocab_size=req.vocab_size
        )
        samples = [inspect_tokenization(tok, s) for s in DEFAULT_INSPECT_SAMPLES]
        return TokenizerTrainResponse(manifest=manifest, samples=samples)

    @app.post("/api/tokenizer/inspect", response_model=TokenizeInspection)
    def api_tokenizer_inspect(req: TokenizerInspectRequest) -> TokenizeInspection:
        if req.tokenizer_path:
            tok = load_tokenizer(req.tokenizer_path)
        else:
            if not (manager.default_tokenizer_dir / "tokenizer.json").is_file():
                # Auto-train a compact starter tokenizer on first inspection
                tok, _ = train_bpe_tokenizer(
                    get_sample_corpus(repeat=25),
                    manager.default_tokenizer_dir,
                    vocab_size=1024,
                )
            else:
                tok = load_tokenizer(manager.default_tokenizer_dir)
        return inspect_tokenization(tok, req.text)

    @app.post("/api/train/start", response_model=TrainJobStatus)
    def api_train_start(req: TrainStartRequest) -> TrainJobStatus:
        return manager.start_training(req)

    @app.get("/api/train/status", response_model=TrainJobStatus)
    def api_train_status() -> TrainJobStatus:
        return manager.get_status()

    @app.post("/api/train/stop", response_model=TrainJobStatus)
    def api_train_stop() -> TrainJobStatus:
        return manager.stop_training()

    @app.get("/api/checkpoints")
    def api_checkpoints() -> list[dict[str, Any]]:
        return list_checkpoints(manager.runs_dir)

    @app.post("/api/playground/generate", response_model=GenerationResult)
    def api_playground_generate(req: PlaygroundGenerateRequest) -> GenerationResult:
        ckpt = _require_checkpoint(req.checkpoint_dir, require_tokenizer=True)
        return generate_with_logprobs(
            checkpoint_dir=ckpt,
            prompt=req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
        )

    @app.post("/api/export", response_model=ExportArtifact)
    def api_export(req: ExportRequest) -> ExportArtifact:
        ckpt = _require_checkpoint(req.checkpoint_dir, require_tokenizer=False)
        out_root = ckpt.parent / "exports"
        if req.format == "safetensors":
            return export_safetensors_bundle(ckpt, out_root / "safetensors")
        dtype: Literal["f16", "f32", "q8_0"] = req.format.removeprefix("gguf_")  # type: ignore[assignment]
        return export_gguf(ckpt, out_root / f"model-{dtype}.gguf", dtype=dtype)

    @app.post("/api/import-hf", response_model=PretrainedImportResult)
    def api_import_hf(req: ImportHfRequest) -> PretrainedImportResult:
        out_dir = manager.runs_dir / f"imported_{_unique_tag()}"
        try:
            return import_hf_checkpoint(req.source, out_dir, name=req.name)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/posttrain/run", response_model=PostTrainResult)
    def api_posttrain_run(req: PostTrainRequest) -> PostTrainResult:
        ckpt = _require_checkpoint(req.checkpoint_dir, require_tokenizer=True)
        out_dir = manager.runs_dir / f"posttrain_{req.method}_{_unique_tag()}"
        lora_cfg = (
            LoraConfig(rank=req.lora_rank, alpha=req.lora_alpha) if req.lora_rank > 0 else None
        )
        if req.method == "sft":
            return run_sft(
                ckpt,
                out_dir,
                max_steps=req.max_steps,
                lr=req.lr,
                lora=lora_cfg,
                device_pref=req.device,
            )
        if req.method == "dpo":
            return run_dpo(
                ckpt,
                out_dir,
                beta=req.beta,
                max_steps=req.max_steps,
                lr=req.lr,
                lora=lora_cfg,
                device_pref=req.device,
            )
        return run_grpo(
            ckpt,
            out_dir,
            group_size=req.group_size,
            max_steps=req.max_steps,
            lr=req.lr,
            lora=lora_cfg,
            device_pref=req.device,
        )

    @app.post("/api/curate", response_model=CurateResponse)
    def api_curate(req: CurateRequest) -> CurateResponse:
        kept, report = curate_documents(req.documents, config=req.config)
        return CurateResponse(report=report, documents=kept)

    @app.post("/api/eval/run", response_model=EvalReport)
    def api_eval_run(req: EvalRunRequest) -> EvalReport:
        ckpt = _require_checkpoint(req.checkpoint_dir, require_tokenizer=True)
        return evaluate_checkpoint(ckpt, device_pref=req.device)

    @app.post("/api/eval/compare", response_model=RegressionComparison)
    def api_eval_compare(req: EvalCompareRequest) -> RegressionComparison:
        base_ckpt = _require_checkpoint(req.base_checkpoint, require_tokenizer=True)
        cand_ckpt = _require_checkpoint(req.candidate_checkpoint, require_tokenizer=True)
        return compare_checkpoints(base_ckpt, cand_ckpt, device_pref=req.device)

    @app.get("/api/collect/presets", response_model=list[HfDatasetPreset])
    def api_collect_presets() -> list[HfDatasetPreset]:
        return list(HF_DATASET_PRESETS.values())

    @app.post("/api/collect/run", response_model=CollectResult)
    def api_collect_run(req: CollectRequest) -> CollectResult:
        try:
            _, res = run_collection(req, datasets_dir=manager.datasets_dir)
            return res
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"{type(exc).__name__}: {exc}") from exc

    @app.get("/api/datasets")
    def api_datasets() -> list[dict[str, Any]]:
        return list_collected_datasets(manager.datasets_dir)

    return manager
