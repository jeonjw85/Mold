# Quickstart

Get Mold running locally and build a first model from scratch.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Node.js 22+ and pnpm 10+ for Mold Studio
- Rust toolchain only if you want to build the Tauri desktop wrapper
- macOS Apple Silicon is recommended for the native MLX backend (PyTorch MPS/CUDA/CPU also works)

## 1. Install Python dependencies

From the repository root:

```bash
uv sync --dev
```

This installs the workspace packages, tests, PyTorch, and MLX automatically on Apple Silicon.

## 2. Build the Studio frontend

```bash
cd apps/mold-studio
pnpm install
pnpm build
cd ../..
```

## 3. Launch Mold Studio

Browser mode:

```bash
uv run mold studio
```

Open <http://127.0.0.1:8420>.

Useful options:

```bash
uv run mold studio --help
uv run mold studio --no-open --port 8420
```

Native desktop mode:

```bash
cd apps/mold-studio
pnpm tauri:dev
```

## First model walkthrough

1. **Curator**: collect and curate a small corpus, or import existing local data.
2. **Tokens**: train a Byte-Level BPE tokenizer and check Korean/English compression.
3. **Compose**: load `blank` or a built-in preset, edit nodes in the Inspector, or paste an IR spec in **JSON**.
4. **PyTorch**: inspect generated `model.py` / `config.json` / `verify.py` and click **Verify Meta**.
5. **Pretrain**: start with the local smoke-test scale to verify the pipeline quickly, then run exact dimensions.
6. **Eval**: measure Perplexity, Bits-Per-Byte, and MCQ accuracy.
7. **Playground**: generate text and inspect token probabilities, logprob, and entropy.

Enable **Eval** and **Playground** after a checkpoint exists. Export a checkpoint to Safetensors or GGUF from the Playground, or download the generated model source from the top bar.

## CLI-only quick start

```bash
uv run mold presets
uv run mold analyze llama-150m --seq-len 2048 --batch-size 4
uv run mold build llama-150m --out ./my-build --backend mlx_local --steps 40 --seq-len 128
uv run mold eval ./my-build/run/checkpoint-final
uv run mold generate ./my-build/run/checkpoint-final --prompt "Transformers " --logprobs
```

## Next steps

- [Mold Studio Guide](studio.md)
- [CLI Reference](cli.md)
- [Data & Training](data-and-training.md)
- [Architecture](../architecture.md)
