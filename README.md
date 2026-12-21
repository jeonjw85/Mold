# Mold

**Local-first LLM Architecture Composer, Static Analyzer, and From-Scratch Build System.**

Mold is an open-source professional toolchain for ML engineers and researchers building generative LLMs from scratch—combining a 2-layer declarative IR, pre-flight static analysis, standalone PyTorch code generation, a local visual IDE (`Mold Studio`), and a complete From-Scratch execution runtime (BPE Tokenizer Lab, Memmap Sharder, Apple MPS/CUDA/CPU Pretrainer, Safetensors & GGUF v3 Export, and Logprob/Entropy Playground).

## Features (Milestones 1–3)

- **2-Layer Architecture IR (`mold-core`)**: Macro repeating/hybrid stages (`BlockStage`) + configurable blocks supporting `Attention` (MHA/GQA/MQA, QK-Norm, Sliding Window), **DeepSeek-V3 `MLA`** (compressed KV latent + decoupled RoPE), **`SSM`** (Mamba-style selective state space), `Dense` (`SwiGLU`/`GeGLU`/`GELU`/`SiLU`/`ReLU`), and sparse **`MoE`** (Top-K routed + shared experts).
- **Pre-Flight Static Analyzer & Linter**: Exact parameter breakdown (0% error cross-verified against `torch.device("meta")`), per-device training VRAM breakdown (DP/TP/ZeRO 0–3, Activation Checkpointing, FlashAttention), exact GEMM + $O(L^2)$ attention FLOPs, context-length scaling sweep (`512 → 32K`), and Apple Silicon / NVIDIA GPU fit matrix.
- **Standalone PyTorch Codegen**: Generates clean, hackable `model.py`, `config.json`, and 0-memory `verify.py` with zero dependency on `mold-core`.
- **From-Scratch Execution Runtime (`mold-runtime`)**:
  - **Tokenizer Lab**: Rust-backed Byte-Level BPE training + multilingual Fertility & byte-compression inspection.
  - **Data Sharder**: Packed `uint16`/`uint32` memory-mapped binary shards (`train.bin`, `val.bin`).
  - **Pretrain Runner**: Local CUDA / Apple Silicon MPS / CPU training with WSD & Cosine LR schedules, AdamW parameter grouping, grad clipping, Safetensors checkpointing & resume, and live sample generation.
  - **Export & Logprob Playground**: Self-contained Safetensors bundles, spec-compliant **GGUF v3** binary export (`f16`/`f32`), and token-level Probability / Logprob / Shannon Entropy / Top-5 candidate debugging.
- **Mold Studio IDE (`apps/mold-studio` + `mold-server`)**: 6-workspace visual IDE (`Composer`, `PyTorch`, `JSON`, `Tokenizer`, `Train`, `Playground`).

## Quickstart

```bash
# 1. Install Python workspace dependencies
uv sync --dev

# 2. Build Mold Studio frontend bundle
cd apps/mold-studio && pnpm install && pnpm build && cd ../..

# 3. Launch Mold Studio visual IDE (opens http://127.0.0.1:8420)
uv run mold studio
```

### CLI Commands

```bash
# List built-in reference presets (gpt2-124m, llama-150m, deepseek-mla-300m, moe-300m, hybrid-150m)
uv run mold presets

# Run pre-flight static analysis
uv run mold analyze deepseek-mla-300m --seq-len 4096 --batch-size 4

# Generate standalone PyTorch model.py + config.json + verify.py
uv run mold codegen deepseek-mla-300m --out ./generated

# Train and inspect a Byte-Level BPE tokenizer
uv run mold tokenizer train --out ./tokenizer --vocab-size 4096
uv run mold tokenizer inspect ./tokenizer "생성형 LLM 테스트"

# Run a complete From-Scratch E2E build (Tokenizer -> Shards -> Pretrain -> Safetensors + GGUF)
uv run mold build llama-150m --out ./my-build --steps 60 --seq-len 128

# Generate text with per-token logprob & Shannon entropy inspection
uv run mold generate ./my-build/run/checkpoint-final --prompt "Transformers " --logprobs
```

## Architecture Boundary

- `packages/mold-core`: Pure-Python IR, static analyzer, PyTorch code generator, and presets (**zero PyTorch import required**—portable to lightweight servers or browser WASM/Pyodide).
- `packages/mold-runtime`: Execution runtime (`torch`, `tokenizers`, `safetensors`, `numpy`) for BPE training, memmap sharding, pretraining, GGUF/Safetensors export, and logprob decoding.
- `packages/mold-server`: Local FastAPI daemon bridging Mold Studio UI, `mold-core`, and `mold-runtime`.
- `packages/mold-cli`: Rich CLI built with Typer (`presets`, `init`, `analyze`, `codegen`, `schema`, `studio`, `tokenizer`, `build`, `generate`, `export`).
- `apps/mold-studio`: React 19 + TypeScript + Vite + React Flow visual IDE.
- `tests/`: Automated unit, API, E2E MPS/CPU runtime, and `torch.device("meta")` cross-verification tests.
