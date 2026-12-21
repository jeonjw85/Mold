"""Mold Core — Pure-Python LLM Architecture IR, Static Analyzer, and Codegen.

This package intentionally has ZERO runtime dependency on PyTorch or CUDA so that
architecture parsing, static verification, and code generation remain portable
across CLI tools, lightweight servers, and browser/WASM demos.
"""

from mold_core.analyzer import AnalysisReport, ParallelismConfig, TrainingSimConfig, analyze
from mold_core.codegen import GeneratedFiles, generate_pytorch_project
from mold_core.ir import ArchitectureSpec, MoldProjectSpec
from mold_core.presets import get_preset, list_presets

__all__ = [
    "AnalysisReport",
    "ArchitectureSpec",
    "GeneratedFiles",
    "MoldProjectSpec",
    "ParallelismConfig",
    "TrainingSimConfig",
    "analyze",
    "generate_pytorch_project",
    "get_preset",
    "list_presets",
]
