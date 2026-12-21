# Mold

**Local-first LLM Architecture Composer, Static Analyzer, and From-Scratch Build System.**

Mold is an open-source professional toolchain for ML engineers and researchers building generative LLMs from scratch—with a declarative IR, pre-flight static analysis (shape, exact parameter count, VRAM, FLOPs, KV cache, scaling laws), clean zero-dependency PyTorch code generation, and an extensible build pipeline.

## Quickstart

```bash
# Install workspace dependencies
uv sync --dev

# List built-in reference architectures
uv run mold presets

# Initialize a new from-scratch LLM project
uv run mold init ./my-llm --preset llama-150m

# Run pre-flight static analysis (shape, VRAM, FLOPs, GPU fit)
uv run mold analyze ./my-llm/arch.json --seq-len 2048 --batch-size 4

# Generate clean standalone PyTorch model.py + config.json
uv run mold codegen ./my-llm/arch.json --out ./my-llm/generated
```

## Architecture Boundary

- `packages/mold-core`: Pure-Python IR, static analyzer, PyTorch code generator, and built-in presets (**zero PyTorch import required**—portable to lightweight servers or browser WASM/Pyodide).
- `packages/mold-cli`: Rich CLI built with Typer (`mold init`, `mold presets`, `mold analyze`, `mold codegen`, `mold schema`).
- `tests/`: Automated unit tests plus `torch.device("meta")` cross-verification proving **0% parameter count mismatch** between static analysis and generated PyTorch modules.
