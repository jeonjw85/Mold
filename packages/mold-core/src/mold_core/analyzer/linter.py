"""Static legality & hardware-efficiency linter for ArchitectureSpec."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from mold_core.ir.architecture import ArchitectureSpec, AttentionMixer, MlaMixer, MoEFfn

FAST_ATTENTION_HEAD_DIMS = frozenset({32, 64, 80, 96, 128, 256})


class LintDiagnostic(BaseModel):
    severity: Literal["error", "warning", "info"]
    code: str
    location: str
    message: str
    suggestion: str | None = None


def lint_architecture(spec: ArchitectureSpec) -> list[LintDiagnostic]:
    """Validate architectural legality (errors) and hardware efficiency (warnings)."""
    diagnostics: list[LintDiagnostic] = []

    # Global checks
    if spec.vocab_size % 64 != 0:
        padded = ((spec.vocab_size + 63) // 64) * 64
        diagnostics.append(
            LintDiagnostic(
                severity="warning",
                code="W001",
                location="vocab_size",
                message=f"vocab_size ({spec.vocab_size}) is not divisible by 64.",
                suggestion=f"Pad vocab_size to {padded} for optimal Tensor Core GEMM throughput.",
            )
        )

    if spec.d_model % 64 != 0:
        diagnostics.append(
            LintDiagnostic(
                severity="warning",
                code="W002",
                location="d_model",
                message=f"d_model ({spec.d_model}) is not divisible by 64.",
                suggestion="Use a multiple of 64 (or 128) for Tensor Core alignment.",
            )
        )

    if spec.final_norm.type == "rms_norm" and spec.final_norm.bias:
        diagnostics.append(
            LintDiagnostic(
                severity="warning",
                code="W005",
                location="final_norm",
                message="RMSNorm does not use a bias parameter; bias=True is ignored.",
                suggestion="Set final_norm.bias = false.",
            )
        )

    if spec.pos_encoding.type != "rope" and spec.pos_encoding.yarn_scale > 1.0:
        diagnostics.append(
            LintDiagnostic(
                severity="warning",
                code="W006",
                location="pos_encoding",
                message=(
                    f"yarn_scale={spec.pos_encoding.yarn_scale} has no effect "
                    f"when pos_encoding.type='{spec.pos_encoding.type}'."
                ),
                suggestion="Use pos_encoding.type='rope' or reset yarn_scale=1.0.",
            )
        )

    if spec.pos_encoding.type == "learned_abs" and spec.max_seq_len >= 8192:
        diagnostics.append(
            LintDiagnostic(
                severity="warning",
                code="W009",
                location="pos_encoding",
                message=(
                    f"Learned absolute positional embeddings at max_seq_len={spec.max_seq_len} "
                    "consume significant parameters and cannot extrapolate context length."
                ),
                suggestion="Consider RoPE or ALiBi for long-context models.",
            )
        )

    total_layers = spec.total_layers
    aspect_ratio = spec.d_model / total_layers
    if aspect_ratio < 16 or aspect_ratio > 256:
        diagnostics.append(
            LintDiagnostic(
                severity="info",
                code="I001",
                location="stages",
                message=(
                    f"Unusual width/depth aspect ratio: d_model/layers = {aspect_ratio:.1f} "
                    f"(d_model={spec.d_model}, layers={total_layers})."
                ),
                suggestion="Typical LLMs stay roughly within 32 to 128.",
            )
        )

    # Check each unique block definition once per stage (avoid spamming repeated identical blocks)
    for stage_idx, stage in enumerate(spec.stages):
        for block_idx, block in enumerate(stage.blocks):
            loc = f"stages[{stage_idx}]({stage.name}).blocks[{block_idx}]({block.name})"

            if block.norm.type == "rms_norm" and block.norm.bias:
                diagnostics.append(
                    LintDiagnostic(
                        severity="warning",
                        code="W005",
                        location=f"{loc}.norm",
                        message="RMSNorm does not use a bias parameter; bias=True is ignored.",
                        suggestion="Set norm.bias = false.",
                    )
                )

            # Mixer checks
            mixer = block.mixer
            if isinstance(mixer, AttentionMixer):
                if mixer.head_dim is None and spec.d_model % mixer.n_heads != 0:
                    diagnostics.append(
                        LintDiagnostic(
                            severity="error",
                            code="E001",
                            location=f"{loc}.mixer",
                            message=(
                                f"d_model ({spec.d_model}) is not divisible by "
                                f"n_heads ({mixer.n_heads}) and head_dim is not set explicitly."
                            ),
                            suggestion="Adjust n_heads to divide d_model or set explicit head_dim.",
                        )
                    )

                if mixer.n_kv_heads > mixer.n_heads or mixer.n_heads % mixer.n_kv_heads != 0:
                    diagnostics.append(
                        LintDiagnostic(
                            severity="error",
                            code="E002",
                            location=f"{loc}.mixer",
                            message=(
                                f"Invalid GQA grouping: n_heads ({mixer.n_heads}) must be "
                                f"divisible by n_kv_heads ({mixer.n_kv_heads})."
                            ),
                            suggestion="Choose n_kv_heads that evenly divides n_heads.",
                        )
                    )

                head_dim = mixer.resolved_head_dim(spec.d_model)
                if spec.pos_encoding.type == "rope" and head_dim % 2 != 0:
                    diagnostics.append(
                        LintDiagnostic(
                            severity="error",
                            code="E003",
                            location=f"{loc}.mixer",
                            message=f"RoPE requires an even head_dim, got {head_dim}.",
                            suggestion="Ensure head_dim is even (typically 64 or 128).",
                        )
                    )

                if head_dim not in FAST_ATTENTION_HEAD_DIMS:
                    diagnostics.append(
                        LintDiagnostic(
                            severity="warning",
                            code="W003",
                            location=f"{loc}.mixer",
                            message=(
                                f"head_dim={head_dim} may fall back from fused "
                                "FlashAttention/SDPA fast paths."
                            ),
                            suggestion="Prefer head_dim in {64, 96, 128}.",
                        )
                    )

                if mixer.sliding_window is not None and mixer.sliding_window >= spec.max_seq_len:
                    diagnostics.append(
                        LintDiagnostic(
                            severity="warning",
                            code="W004",
                            location=f"{loc}.mixer",
                            message=(
                                f"sliding_window ({mixer.sliding_window}) >= "
                                f"max_seq_len ({spec.max_seq_len}); equivalent to full attention."
                            ),
                            suggestion="Set sliding_window < max_seq_len or None.",
                        )
                    )
            elif isinstance(mixer, MlaMixer):
                if mixer.qk_rope_head_dim % 2 != 0:
                    diagnostics.append(
                        LintDiagnostic(
                            severity="error",
                            code="E005",
                            location=f"{loc}.mixer",
                            message=(
                                f"MLA decoupled RoPE dim "
                                f"(qk_rope_head_dim={mixer.qk_rope_head_dim}) must be even."
                            ),
                            suggestion="Set qk_rope_head_dim to an even number (e.g. 16, 32, 64).",
                        )
                    )
                uncompressed_kv = 2 * mixer.n_heads * mixer.v_head_dim
                if mixer.kv_lora_rank + mixer.qk_rope_head_dim >= uncompressed_kv:
                    diagnostics.append(
                        LintDiagnostic(
                            severity="warning",
                            code="W010",
                            location=f"{loc}.mixer",
                            message=(
                                f"MLA cache width ({mixer.kv_lora_rank + mixer.qk_rope_head_dim}) "
                                f">= uncompressed KV ({uncompressed_kv}); loses KV compression."
                            ),
                            suggestion="Reduce kv_lora_rank well below n_heads * v_head_dim.",
                        )
                    )
                if mixer.qk_head_dim not in FAST_ATTENTION_HEAD_DIMS:
                    diagnostics.append(
                        LintDiagnostic(
                            severity="warning",
                            code="W011",
                            location=f"{loc}.mixer",
                            message=(
                                f"MLA qk_head_dim={mixer.qk_head_dim} "
                                f"({mixer.qk_nope_head_dim}+{mixer.qk_rope_head_dim}) "
                                "may not hit fused SDPA fast paths."
                            ),
                            suggestion="Pick qk_nope + qk_rope head_dim in {64, 96, 128, 256}.",
                        )
                    )

            # FFN checks
            ffn = block.ffn
            if ffn.intermediate_size % 64 != 0:
                diagnostics.append(
                    LintDiagnostic(
                        severity="warning",
                        code="W002",
                        location=f"{loc}.ffn",
                        message=(
                            f"intermediate_size ({ffn.intermediate_size}) is not divisible by 64."
                        ),
                        suggestion="Round intermediate_size to a multiple of 64 or 128.",
                    )
                )

            if isinstance(ffn, MoEFfn):
                if ffn.top_k > ffn.num_experts:
                    diagnostics.append(
                        LintDiagnostic(
                            severity="error",
                            code="E004",
                            location=f"{loc}.ffn",
                            message=(
                                f"MoE top_k ({ffn.top_k}) exceeds num_experts ({ffn.num_experts})."
                            ),
                            suggestion=f"Set top_k <= {ffn.num_experts}.",
                        )
                    )
                if ffn.num_experts == 1:
                    diagnostics.append(
                        LintDiagnostic(
                            severity="warning",
                            code="W007",
                            location=f"{loc}.ffn",
                            message="MoE with num_experts=1 adds router overhead without sparsity.",
                            suggestion="Use DenseFfn or increase num_experts >= 2.",
                        )
                    )

    return diagnostics
