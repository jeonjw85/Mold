# Mold

**Local-first LLM Architecture Composer, Static Analyzer, and From-Scratch Build System.**

Mold is an open-source professional toolchain for ML engineers and researchers building generative LLMs from scratch (and extending to open-weight post-training)—combining a pure-Python 2-layer Architecture IR, pre-flight static analysis, standalone PyTorch codegen, native **Apple Silicon MLX** & PyTorch execution engines, **Hugging Face open-weight import + native LoRA / SFT / DPO / GRPO**, a **Parquet/PDF/MinHash Data Curator**, **Perplexity/BPB & MCQ Evaluation Suite**, a **React Flow Visual IDE (`Mold Studio`)**, and a **Tauri v2 native desktop wrapper**.

## Capabilities (Milestones 1–4)

- **2-Layer Architecture IR (`mold-core`, zero PyTorch dependency)**:
  - Macro repeating/hybrid stages (`BlockStage`) + Block mixers (`Attention` MHA/GQA/MQA/QK-Norm/SlidingWindow, **DeepSeek-V3 `MLA`**, **`SSM`** Mamba-style) and FFNs (`Dense` SwiGLU/GeGLU/GELU/SiLU/ReLU, sparse **`MoE`** Top-K routed + shared experts).
  - Pre-flight Linter (`E001`–`E005`, `W001`–`W011`), exact parameter count (0% mismatch cross-verified on `torch.device("meta")`), per-device training VRAM breakdown (DP/TP/ZeRO 0–3, Activation Checkpointing, FlashAttention), exact GEMM + $O(L^2)$ attention FLOPs, context sweep (`512 → 32K`), and Apple Silicon / NVIDIA GPU fit matrix.
  - Clean standalone `model.py` + `config.json` + `verify.py` codegen.
- **From-Scratch & Post-Training Execution Runtime (`mold-runtime`)**:
  - **Dual Compute Backends**: PyTorch (`cuda` / Apple `mps` / `cpu`) AND native **Apple Silicon MLX (`backend: mlx_local`)** with PyTorch-compatible `model.safetensors` cross-loading.
  - **Tokenizer Lab & Memmap Sharder**: Rust-backed Byte-Level BPE training + Fertility/byte-compression analysis + packed `uint16`/`uint32` memmap shards.
  - **Open-Weight Import & Post-Training**: Import HF Llama/Qwen2/Qwen3/Mistral/GPT-2 configs & Safetensors → native zero-dependency **LoRA** (exact merge + delta adapter) → **SFT** (prompt-masked), **DPO**, and **GRPO / RLVR**.
  - **Data Curator & Eval Suite**: Parquet/PDF/JSONL/TXT ingest, quality filters, PII masking (`<EMAIL>`, `<PHONE>`, `<IP>`, `<RRN>`), Exact + **MinHash LSH** near-deduplication, Perplexity/Bits-Per-Byte, Log-Likelihood MCQ benchmarks, and checkpoint regression comparison.
  - **Export & Logprob Playground**: Safetensors bundles, pure-Python **GGUF v3** binary writer (`f16`/`f32`), and token-level Probability / Logprob / Shannon Entropy / Top-5 candidate debugging.
- **Mold Studio IDE & Tauri v2 Desktop App (`apps/mold-studio`)**:
  - 6-workspace IDE (`Composer`, `PyTorch`, `JSON`, `Tokenizer`, `Train`, `Playground`) + thin Tauri v2 native desktop shell (`apps/mold-studio/src-tauri`) with auto-managed local `mold-server`.

## Quickstart

```bash
# 1. Install Python workspace dependencies (installs Apple MLX automatically on Apple Silicon)
uv sync --dev

# 2. Build Mold Studio frontend bundle
cd apps/mold-studio && pnpm install && pnpm build && cd ../..

# 3. Launch Mold Studio visual IDE (opens http://127.0.0.1:8420)
uv run mold studio
```

### CLI Commands

```bash
# Pre-flight architecture analysis & standalone PyTorch codegen
uv run mold presets
uv run mold analyze deepseek-mla-300m --seq-len 4096 --batch-size 4
uv run mold codegen deepseek-mla-300m --out ./generated

# Automated Data Collection (HF Hub / Wikipedia / arXiv / Git / robots-safe URLs)
uv run mold collect --source hf_dataset --preset tinystories --max-docs 500 --out ./datasets
uv run mold collect --source wikipedia --lang ko --query "인공지능" --max-docs 30 --out ./datasets

# Data curation (Parquet / PDF / JSONL / TXT -> PII masked + MinHash deduplicated)
uv run mold curate ./raw/*.parquet ./papers/*.pdf --out ./curated.parquet

# From-scratch E2E build (PyTorch MPS/CUDA or native Apple MLX)
uv run mold build llama-150m --out ./my-build --backend mlx_local --steps 60 --seq-len 128

# Open-weight HF import + LoRA SFT / DPO / GRPO post-training
uv run mold import-hf ./local-llama --out ./imported
uv run mold posttrain ./my-build/run/checkpoint-final --method dpo --lora-rank 8 --steps 20

# Automated evaluation & checkpoint regression diff
uv run mold eval ./my-build/run/checkpoint-final
uv run mold eval ./posttrained/checkpoint-final --compare ./my-build/run/checkpoint-final

# Interactive generation with per-token logprob & Shannon entropy table
uv run mold generate ./my-build/run/checkpoint-final --prompt "Transformers " --logprobs
```

### Native Desktop Build (Tauri v2)

```bash
cd apps/mold-studio
pnpm tauri:dev    # Run native macOS/Linux/Windows desktop window in dev mode
pnpm tauri:build  # Build distributable native bundle (.app / .dmg / .AppImage)
```
