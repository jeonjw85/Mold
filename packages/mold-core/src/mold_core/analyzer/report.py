"""Unified pre-flight analysis entrypoint (`analyze`)."""

from __future__ import annotations

from pydantic import BaseModel

from mold_core.analyzer.linter import LintDiagnostic, lint_architecture
from mold_core.analyzer.metrics import (
    ContextSweepPoint,
    FlopsBreakdown,
    HardwareFit,
    MemoryBreakdown,
    ParameterBreakdown,
    ScalingEstimate,
    TrainingSimConfig,
    compute_context_sweep,
    compute_flops,
    compute_memory,
    compute_parameters,
    compute_scaling_and_hardware,
)
from mold_core.ir.architecture import ArchitectureSpec


class AnalysisReport(BaseModel):
    architecture_name: str
    total_layers: int
    sim_config: TrainingSimConfig
    diagnostics: list[LintDiagnostic]
    parameters: ParameterBreakdown
    flops: FlopsBreakdown
    memory: MemoryBreakdown
    scaling: ScalingEstimate
    hardware_fits: list[HardwareFit]
    context_sweep: list[ContextSweepPoint]

    @property
    def is_valid(self) -> bool:
        return not any(d.severity == "error" for d in self.diagnostics)

    @property
    def error_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == "error")

    @property
    def warning_count(self) -> int:
        return sum(1 for d in self.diagnostics if d.severity == "warning")


def analyze(
    spec: ArchitectureSpec,
    sim: TrainingSimConfig | None = None,
) -> AnalysisReport:
    """Run full pre-flight static analysis on an ArchitectureSpec."""
    sim_cfg = sim or TrainingSimConfig()
    diagnostics = lint_architecture(spec)
    parameters = compute_parameters(spec)
    flops = compute_flops(spec, parameters, sim_cfg)
    memory = compute_memory(spec, parameters, sim_cfg)
    scaling, hardware_fits = compute_scaling_and_hardware(parameters, flops, memory, sim_cfg)
    context_sweep = compute_context_sweep(spec, parameters, sim_cfg)

    return AnalysisReport(
        architecture_name=spec.name,
        total_layers=spec.total_layers,
        sim_config=sim_cfg,
        diagnostics=diagnostics,
        parameters=parameters,
        flops=flops,
        memory=memory,
        scaling=scaling,
        hardware_fits=hardware_fits,
        context_sweep=context_sweep,
    )
