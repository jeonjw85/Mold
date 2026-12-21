# Mold

**Local-first LLM Architecture Composer, Static Analyzer, and From-Scratch Build System.**

Mold is an open-source professional toolchain for ML engineers and researchers building generative LLMs from scratch—combining a 2-layer declarative IR, pre-flight static analysis (shape, exact parameter count, VRAM, FLOPs, KV/SSM cache, context-length sweep, scaling laws), clean standalone PyTorch code generation, and a local visual IDE (`Mold Studio`).

## Features (Milestone 1 & 2)

- **2-Layer Architecture IR**: Macro repeating/hybrid stages (`BlockStage`) + configurable blocks supporting `Attention` (MHA/GQA/MQA, QK-Norm, Sliding Window), **DeepSeek-V3 `MLA`** (compressed KV latent + decoupled RoPE), **`SSM`** (Mamba-style selective state space), `Dense` (`SwiGLU`/`GeGLU`/`GELU`/`SiLU`/`ReLU`), and sparse **`MoE`** (Top-K routed + shared experts).
- **Pre-Flight Static Analyzer & Linter**: Exact parameter breakdown (0% error cross-verified against `torch.device("meta")`), per-device training VRAM breakdown (DP/TP/ZeRO 0–3, Activation Checkpointing, FlashAttention), exact GEMM + $O(L^2)$ attention FLOPs, context-length scaling sweep (`512 → 32K`), and Apple Silicon / NVIDIA GPU fit matrix.
- **Standalone PyTorch Codegen**: Generates clean, hackable `model.py`, `config.json`, and 0-memory `verify.py` with zero dependency on `mold-core`.
- **Mold Studio IDE**: Local FastAPI backend + React Flow 2-layer architecture composer, real-time VRAM/FLOPs/Context Scaling dashboard, live syntax-highlighted PyTorch code view with 1-click `torch.device("meta")` parity check, and 2-way `arch.json` sync.

## Quickstart

```bash
# 1. Install Python workspace dependencies
uv sync --dev

# 2. Build Mold Studio frontend bundle (one-time or after UI edits)
cd apps/mold-studio && pnpm install && pnpm build && cd ../..

# 3. Launch Mold Studio visual IDE (opens http://127.0.0.1:8420)
uv run mold studio

# Or bind directly to a project's arch.json for 2-way file saving:
uv run mold init ./my-llm --preset deepseek-mla-300m
uv run mold studio ./my-llm/arch.json
```

### CLI Commands

```bash
# List built-in reference presets (gpt2-124m, llama-150m, deepseek-mla-300m, moe-300m, hybrid-150m)
uv run mold presets

# Run pre-flight static analysis
uv run mold analyze deepseek-mla-300m --seq-len 4096 --batch-size 4

# Generate standalone PyTorch model.py + config.json + verify.py
uv run mold codegen deepseek-mla-300m --out ./generated
```

## Architecture Boundary

- `packages/mold-core`: Pure-Python IR, static analyzer, PyTorch code generator, and built-in presets (**zero PyTorch import required**—portable to lightweight servers or browser WASM/Pyodide).
- `packages/mold-server`: Local FastAPI daemon bridging Mold Studio UI and `mold-core`, including optional live `torch.device("meta")` parity verification.
- `packages/mold-cli`: Rich CLI built with Typer (`mold presets`, `mold init`, `mold analyze`, `mold codegen`, `mold schema`, `mold studio`).
- `apps/mold-studio`: React 19 + TypeScript + Vite + React Flow visual IDE.
- `tests/`: Automated unit, API, and `torch.device("meta")` cross-verification tests.
