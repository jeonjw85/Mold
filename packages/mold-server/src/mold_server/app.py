"""FastAPI local daemon serving Mold Studio API and static frontend bundle."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from mold_core.analyzer import (
    HARDWARE_PROFILES,
    AnalysisReport,
    HardwareProfile,
    LintDiagnostic,
    TrainingSimConfig,
    analyze,
    lint_architecture,
)
from mold_core.codegen import generate_pytorch_project
from mold_core.ir import ArchitectureSpec
from mold_core.presets import get_preset, list_presets
from mold_server.runtime_routes import register_runtime_routes


def _mlx_available() -> bool:
    return importlib.util.find_spec("mlx") is not None


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def _default_studio_dist() -> Path | None:
    """Locate built `apps/mold-studio/dist` relative to monorepo root if present."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "apps" / "mold-studio" / "dist"
        if (candidate / "index.html").is_file():
            return candidate
    return None


class PresetSummary(BaseModel):
    name: str
    description: str
    total_layers: int
    d_model: int
    vocab_size: int
    max_seq_len: int
    total_params: int
    active_params: int
    kv_cache_bytes_per_token: int


class WorkspaceResponse(BaseModel):
    spec: ArchitectureSpec
    arch_file: str | None = None


class SaveWorkspaceRequest(BaseModel):
    spec: ArchitectureSpec


class AnalyzeRequest(BaseModel):
    spec: ArchitectureSpec
    sim: TrainingSimConfig = Field(default_factory=TrainingSimConfig)


class CodegenRequest(BaseModel):
    spec: ArchitectureSpec


class CodegenResponse(BaseModel):
    valid: bool
    diagnostics: list[LintDiagnostic]
    config_json: str | None = None
    model_py: str | None = None
    verify_py: str | None = None


class MetaVerifyResponse(BaseModel):
    available: bool
    verified: bool
    expected_params: int | None = None
    actual_params: int | None = None
    logits_shape: list[int] | None = None
    elapsed_ms: float | None = None
    error: str | None = None


def create_app(
    arch_file: Path | None = None,
    preset: str = "deepseek-mla-300m",
    static_dir: Path | None = None,
    runs_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(
        title="Mold Studio API",
        version="0.1.0",
        description="Local-first LLM Architecture Composer, Static Analyzer, and Codegen API",
    )

    @app.exception_handler(FileNotFoundError)
    async def _handle_not_found(_request: Request, exc: FileNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def _handle_value_error(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(KeyError)
    async def _handle_key_error(_request: Request, exc: KeyError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": f"Missing key: {exc}"})

    @app.exception_handler(Exception)
    async def _handle_unexpected(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": f"{type(exc).__name__}: {exc}"},
        )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8420",
            "http://127.0.0.1:8420",
            "http://tauri.localhost",
            "https://tauri.localhost",
            "tauri://localhost",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    resolved_arch_file = arch_file.resolve() if arch_file is not None else None
    effective_runs_dir = (
        runs_dir.resolve()
        if runs_dir is not None
        else (
            resolved_arch_file.parent / ".mold_runs"
            if resolved_arch_file is not None
            else Path.cwd() / ".mold_studio_runs"
        )
    )
    register_runtime_routes(app, effective_runs_dir)

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": "0.1.0",
            "arch_file": str(resolved_arch_file) if resolved_arch_file else None,
            "torch_available": _torch_available(),
            "mlx_available": _mlx_available(),
        }

    @app.get("/api/presets", response_model=list[PresetSummary])
    def api_list_presets() -> list[PresetSummary]:
        items: list[PresetSummary] = []
        for spec in list_presets():
            rep = analyze(spec)
            items.append(
                PresetSummary(
                    name=spec.name,
                    description=spec.description,
                    total_layers=spec.total_layers,
                    d_model=spec.d_model,
                    vocab_size=spec.vocab_size,
                    max_seq_len=spec.max_seq_len,
                    total_params=rep.parameters.total_params,
                    active_params=rep.parameters.active_params,
                    kv_cache_bytes_per_token=rep.memory.kv_cache_bytes_per_token,
                )
            )
        return items

    @app.get("/api/presets/{name}", response_model=ArchitectureSpec)
    def api_get_preset(name: str) -> ArchitectureSpec:
        try:
            return get_preset(name)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/hardware", response_model=list[HardwareProfile])
    def api_hardware() -> list[HardwareProfile]:
        return list(HARDWARE_PROFILES.values())

    @app.get("/api/workspace", response_model=WorkspaceResponse)
    def api_workspace() -> WorkspaceResponse:
        if resolved_arch_file is not None and resolved_arch_file.is_file():
            try:
                spec = ArchitectureSpec.from_json_file(resolved_arch_file)
            except (OSError, ValueError, ValidationError) as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"Failed to load '{resolved_arch_file.name}': {exc}",
                ) from exc
            return WorkspaceResponse(spec=spec, arch_file=str(resolved_arch_file))
        try:
            spec = get_preset(preset)
        except KeyError:
            spec = get_preset("llama-150m")
        return WorkspaceResponse(
            spec=spec,
            arch_file=str(resolved_arch_file) if resolved_arch_file else None,
        )

    @app.post("/api/workspace/save")
    def api_save_workspace(req: SaveWorkspaceRequest) -> dict[str, Any]:
        if resolved_arch_file is None:
            raise HTTPException(
                status_code=400,
                detail="No arch.json file bound. Launch via `mold studio <path>` to save.",
            )
        try:
            saved = req.spec.save_json(resolved_arch_file)
        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to save '{resolved_arch_file}': {exc}",
            ) from exc
        return {"saved": True, "arch_file": str(saved)}

    @app.post("/api/spec/validate", response_model=ArchitectureSpec)
    def api_validate_spec(payload: dict[str, Any]) -> ArchitectureSpec:
        try:
            return ArchitectureSpec.model_validate(payload)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in exc.errors()
            )
            raise HTTPException(status_code=422, detail=details or str(exc)) from exc

    @app.post("/api/analyze", response_model=AnalysisReport)
    def api_analyze(req: AnalyzeRequest) -> AnalysisReport:
        return analyze(req.spec, req.sim)

    @app.post("/api/codegen", response_model=CodegenResponse)
    def api_codegen(req: CodegenRequest) -> CodegenResponse:
        diags = lint_architecture(req.spec)
        if any(d.severity == "error" for d in diags):
            return CodegenResponse(valid=False, diagnostics=diags)
        generated = generate_pytorch_project(req.spec)
        return CodegenResponse(
            valid=True,
            diagnostics=diags,
            config_json=generated.config_json,
            model_py=generated.model_py,
            verify_py=generated.verify_py,
        )

    @app.post("/api/verify/meta", response_model=MetaVerifyResponse)
    def api_verify_meta(req: CodegenRequest) -> MetaVerifyResponse:
        if not _torch_available():
            return MetaVerifyResponse(
                available=False,
                verified=False,
                error="PyTorch is not installed in this Python environment.",
            )

        diags = lint_architecture(req.spec)
        errors = [d for d in diags if d.severity == "error"]
        if errors:
            return MetaVerifyResponse(
                available=True,
                verified=False,
                error="; ".join(f"[{e.code}] {e.message}" for e in errors),
            )

        import torch

        t0 = time.perf_counter()
        rep = analyze(req.spec)
        generated = generate_pytorch_project(req.spec)
        namespace: dict[str, Any] = {}
        try:
            exec(compile(generated.model_py, "<mold_generated>", "exec"), namespace)
            with torch.device("meta"):
                model = namespace["MoldLLM"](namespace["MODEL_CONFIG"])
                actual_params = sum(p.numel() for p in model.parameters())
                seq_len = min(16, req.spec.max_seq_len)
                dummy = torch.zeros((2, seq_len), dtype=torch.long)
                logits, loss = model(dummy, targets=dummy)
                logits_shape = list(logits.shape)
                if actual_params != rep.parameters.total_params:
                    return MetaVerifyResponse(
                        available=True,
                        verified=False,
                        expected_params=rep.parameters.total_params,
                        actual_params=actual_params,
                        logits_shape=logits_shape,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        error="Parameter count mismatch between analyzer and PyTorch model.",
                    )
                if loss is None or tuple(loss.shape) != ():
                    return MetaVerifyResponse(
                        available=True,
                        verified=False,
                        error="Expected scalar cross-entropy loss on meta forward pass.",
                    )
        except Exception as exc:  # noqa: BLE001
            return MetaVerifyResponse(
                available=True,
                verified=False,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                error=f"{type(exc).__name__}: {exc}",
            )

        return MetaVerifyResponse(
            available=True,
            verified=True,
            expected_params=rep.parameters.total_params,
            actual_params=actual_params,
            logits_shape=logits_shape,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    dist_dir = static_dir or _default_studio_dist()
    if dist_dir is not None and (dist_dir / "index.html").is_file():
        dist_root = dist_dir.resolve()
        assets_dir = dist_root / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="studio-assets")

        index_html = dist_root / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found")
            if full_path:
                candidate = (dist_root / full_path).resolve()
                if not candidate.is_relative_to(dist_root):
                    raise HTTPException(status_code=404, detail="Not found")
                if candidate.is_file():
                    return FileResponse(candidate)
            return FileResponse(index_html)

    return app
