# Architecture

Mold is organized as a local Python workspace with a React/Tauri frontend.

```mermaid
flowchart TB
    subgraph Core[mold-core]
        IR[ArchitectureSpec IR]
        Lint[Linter & Analyzer]
        Codegen[PyTorch Codegen]
    end
    subgraph Runtime[mold-runtime]
        Data[Collector & Curator]
        Tok[Tokenizer & Shards]
        Train[PyTorch / MLX Pretrain]
        Post[HF Import & LoRA SFT / DPO / GRPO]
        Eval[Eval & Generate]
        Export[Safetensors / GGUF Export]
    end
    subgraph Server[mold-server]
        API[FastAPI Runtime & Studio API]
    end
    subgraph Studio[mold-studio]
        Web[React Flow Studio UI]
        Tauri[Tauri v2 Desktop Shell]
    end
    CLI[mold-cli]

    Studio --> Server
    Tauri --> Server
    CLI --> Core
    CLI --> Runtime
    Server --> Core
    Server --> Runtime
```

## Packages

| Package | Responsibility |
| --- | --- |
| `packages/mold-core` | Pure-Python ArchitectureSpec IR, linter, analyzer, codegen, built-in presets |
| `packages/mold-runtime` | Collector, curator, tokenizer, memmap shards, training backends, post-training, evaluation, export |
| `packages/mold-server` | FastAPI daemon serving Studio API and static frontend |
| `packages/mold-cli` | Typer CLI entry point (`mold`) |
| `apps/mold-studio` | React 19 + Vite + React Flow IDE |
| `apps/mold-studio/src-tauri` | Tauri v2 desktop wrapper with local backend supervision |

## 2-Layer Architecture IR

`ArchitectureSpec` lives in `packages/mold-core/src/mold_core/ir/architecture.py`.

### Layer 1: Macro graph

`TokenEmbedding -> repeated BlockStages -> Final Norm -> LM Head`

- `BlockStage` has a `repeat` count and an ordered list of `blocks`, so both uniform transformers and hybrid cycles are represented directly.
- Positional encoding: RoPE (`interleaved` or `neox`), ALiBi, learned absolute, or NoPE.
- Word embeddings can be tied to the LM head.
- Global init settings include `std` and GPT-2 / μP / none residual scaling.

### Layer 2: Block

Each `BlockSpec` combines:

- normalization (`rms_norm` or `layer_norm`, epsilon, bias) with pre/post placement
- a sequence mixer
- a feed-forward network

Mixers:

- **Attention**: MHA, GQA, or MQA, with optional QK-Norm, sliding window, QKV/O bias, and dropout.
- **MLA**: DeepSeek-V2/V3 style compressed KV latent and decoupled RoPE dimensions.
- **SSM**: Mamba-style selective state space mixer with expand, state size, conv width, and dt rank.

FFNs:

- **Dense**: SwiGLU, GeGLU, GeGLU (tanh), GELU, GELU (tanh), SiLU, or ReLU.
- **MoE**: top-K routed experts, optional shared experts, router auxiliary loss coefficient, and bias toggle.

## Static analyzer and linter

`mold_core.analyzer` provides:

- structural and semantic lint diagnostics (`E001` to `E005` errors, `W001` to `W011` warnings)
- exact parameter breakdown (embedding, attention/MLA/SSM, dense/MoE FFN, norms, head, tied embeddings)
- training VRAM breakdown (weights, gradients, optimizer, activations, logits CE, overhead) with DP/TP, ZeRO 0-3, activation checkpointing, and FlashAttention/SDPA options
- exact GEMM plus attention quadratic FLOPs per token and comparison against the 6N rule
- KV/SSM state size and context sweep from 512 to 32K
- Apple Silicon and NVIDIA hardware fit matrix

Parameter counts are cross-checked against generated PyTorch models on `torch.device("meta")`.

## Codegen

`mold_core.codegen.generate_pytorch_project` produces:

- `model.py`: standalone PyTorch model implementing `MoldLLM` and `MODEL_CONFIG`
- `config.json`: serialized model configuration
- `verify.py`: local parity/verification script

Studio's PyTorch workspace displays these files and can run the same meta-device verification.

## Runtime

### Data and tokenizer

- `collector.py`: HF Datasets Server, Wikipedia Action API, arXiv, local/public Git repos, and robots-aware URL reader. Supports automatic curation.
- `curator.py`: local document ingest, quality filters, PII masking, exact and MinHash LSH dedup.
- `tokenizer.py`: Byte-Level BPE training and inspection using Hugging Face `tokenizers`.
- `data.py`: packed memmap shards with `uint16` or `uint32` token storage.

### Training

- `train.py`: PyTorch training loop with WSD/cosine/constant schedules, checkpointing, and sample generation.
- `mlx_backend.py`: native Apple Silicon MLX implementation with PyTorch-compatible Safetensors weights and AdamW parity.
- `pipeline.py`: end-to-end build orchestrator used by `mold build` and Studio Pretrain.

### Post-training and evaluation

- `pretrained.py`: HF Llama/Qwen2/Qwen3/Mistral/GPT-2 config and Safetensors import.
- `lora.py` / `posttrain.py`: native LoRA merge/delta adapters, prompt-masked SFT, DPO, and GRPO/RLVR.
- `eval_suite.py`: Perplexity, Bits-Per-Byte, MCQ log-likelihood scoring, and checkpoint regression diff.
- `playground.py`: token-level generation stats including probability, logprob, Shannon entropy, and top-5 candidates.
- `export.py`: Safetensors bundles and pure-Python GGUF v3 writer (`f16`, `f32`, `q8_0`) with optional chat template metadata.

## Server and Studio

`mold-server` exposes `/api/*` endpoints for presets, analysis, codegen, meta verification, tokenizer, training status, checkpoints, playground, export, curation, collection, HF import, post-training, and evaluation. It also serves the built frontend from `apps/mold-studio/dist`.

Studio uses React 19, React Flow, Tailwind CSS v4, and lucide icons. UI strings are localized through `apps/mold-studio/src/i18n.tsx` with Korean and English support.

The Tauri v2 shell starts `mold studio` on `127.0.0.1:8420` if a healthy backend is not already running, and terminates its child process group on exit. Vite dev mode binds to `127.0.0.1:5173` to match the Tauri `devUrl`.

## Built-in presets

| Preset | Layers | Total params | Active params | Highlights |
| --- | ---: | ---: | ---: | --- |
| `blank` | 1 | 9.13M | 9.13M | Minimal starter skeleton, ready to customize |
| `gpt2-124m` | 12 | 124.44M | 124.44M | GPT-2 Small baseline |
| `llama-150m` | 20 | 151.03M | 151.03M | GQA + RoPE + RMSNorm + QK-Norm + SwiGLU |
| `moe-300m` | 12 | 298.94M | 129.07M | Sparse MoE with routed and shared experts |
| `deepseek-mla-300m` | 12 | 295.26M | 125.39M | MLA compressed KV plus Sparse MoE |
| `hybrid-150m` | 16 | 152.23M | 152.23M | 3:1 SSM and Attention hybrid cycle |

Presets are defined in `packages/mold-core/src/mold_core/presets/builtin.py`.
