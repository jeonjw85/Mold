<div align="center">
  <p><strong>English</strong> | <a href="README.ko.md">한국어</a></p>
  <img src="docs/assets/logo.svg" width="84" height="84" alt="Mold logo" />
  <h1>Mold</h1>
  <p><strong>Compose it. Analyze it. Train it from scratch.</strong></p>
  <p>Local-first LLM Architecture Composer, Pre-flight Static Analyzer, and From-Scratch Build System.</p>

  <p>
    <a href="https://github.com/jeonjw85/Mold/actions/workflows/ci.yml"><img src="https://github.com/jeonjw85/Mold/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI" /></a>
    <a href="https://github.com/jeonjw85/Mold/releases"><img src="https://img.shields.io/github/v/release/jeonjw85/Mold" alt="Latest Release" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="MIT License" /></a>
    <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
    <img src="https://img.shields.io/badge/PyTorch-MPS%20%7C%20CUDA-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch" />
    <img src="https://img.shields.io/badge/Apple%20MLX-Metal-black?logo=apple&logoColor=white" alt="Apple MLX" />
    <img src="https://img.shields.io/badge/Tauri-v2-24C8DB?logo=tauri&logoColor=white" alt="Tauri v2" />
    <img src="https://img.shields.io/badge/UI-KO%20%7C%20EN-4f8a5b" alt="Korean / English UI" />
  </p>
</div>

<p align="center">
  <img src="docs/assets/demo.gif" alt="Mold Studio demo: Compose, Curator, Pretrain, Eval, Playground" width="900" />
  <br />
  <a href="docs/assets/demo.mp4">Watch the MP4 demo</a>
</p>

Mold is an open-source toolchain for ML engineers and researchers who want to design,
analyze, and train generative LLMs from scratch. Build an architecture visually or as JSON,
verify it before touching a GPU, generate standalone PyTorch code, curate data, train with
PyTorch or native Apple Silicon MLX, and debug token probabilities in one local workspace.

## Highlights

- **Architecture IR & Static Analysis**: 2-layer pure-Python IR with MLA, SSM, MoE,
  exact parameter counts, VRAM/FLOPs/context analysis, linter diagnostics, and a hardware
  fit matrix.
- **Standalone PyTorch Codegen**: generate clean `model.py`, `config.json`, and `verify.py`,
  then verify exact parity on `torch.device("meta")`.
- **From-Scratch Runtime**: Byte-Level BPE tokenizer, memmap shards, PyTorch
  (`cuda` / `mps` / `cpu`) and native Apple MLX training backends, Safetensors and GGUF v3
  export.
- **Data, Post-Training & Evaluation**: data collection and curation with PII masking and
  MinHash dedup, HF open-weight import, LoRA SFT / DPO / GRPO, Perplexity / Bits-Per-Byte /
  MCQ evaluation, and a token-level logprob playground.
- **Mold Studio**: local visual IDE with Korean / English UI, available in the browser or
  as a Tauri v2 desktop app.

```mermaid
flowchart LR
    A[Curator] --> B[Tokens] --> C[Compose / JSON]
    C --> D[PyTorch Codegen] --> E[Pretrain]
    E --> F[Eval] --> G[Playground]
    F -. optional .-> H[Post-FT]
```

## Download

Prebuilt desktop builds are available on [GitHub Releases](https://github.com/jeonjw85/Mold/releases/latest):

- macOS (Apple Silicon): `.dmg` installer (also a zipped `.app`)
- Windows (x64): NSIS `.exe` installer
- Python packages: wheels and source archives for `mold-core`, `mold-runtime`, `mold-server`, and `mold-cli`

Prebuilt desktop builds are currently unsigned. On macOS, use right-click → Open if Gatekeeper blocks the app.

## Quickstart

```bash
# 1. Install Python workspace dependencies
uv sync --dev

# 2. Build Mold Studio frontend
cd apps/mold-studio && pnpm install && pnpm build && cd ../..

# 3. Launch Mold Studio
uv run mold studio
```

Open <http://127.0.0.1:8420>, or run the native desktop shell:

```bash
cd apps/mold-studio
pnpm tauri:dev
```

## Documentation

| Guide | What it covers |
| --- | --- |
| [Quickstart](docs/guides/quickstart.md) | Requirements, install, launch, and first model walkthrough |
| [Mold Studio Guide](docs/guides/studio.md) | Compose, JSON, PyTorch, Curator, Tokens, Pretrain, Eval, Playground, Tauri desktop |
| [Architecture](docs/architecture.md) | IR, analyzer, codegen, runtime, server, packages, and built-in presets |
| [Benchmarks & Verification](docs/benchmarks.md) | Parameter parity, MLX/PyTorch checks, local training throughput, eval examples |
| [CLI Reference](docs/guides/cli.md) | All commands and common workflows |
| [Data & Training](docs/guides/data-and-training.md) | Collection, curation, tokenizer, pretraining, post-training, evaluation, export |
| [Development](docs/guides/development.md) | Repo layout, tests, linting, frontend build, Tauri build, CI |

## Built-in Presets

`blank` · `gpt2-124m` · `llama-150m` · `moe-300m` · `deepseek-mla-300m` · `hybrid-150m`

```bash
uv run mold presets
```

## Contributing

Issues and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and checks, and [SECURITY.md](SECURITY.md) for reporting vulnerabilities.

## License

[MIT](LICENSE)
