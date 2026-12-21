# CLI Reference

All commands are available from the repository root with `uv run mold`. Run `uv run mold <command> --help` for the full option list.

## Command overview

| Command | Purpose |
| --- | --- |
| `presets` | List built-in architecture presets |
| `init` | Create a new project with `mold.yaml` and `arch.json` |
| `analyze` | Run lint, parameter, VRAM, FLOPs, context, and hardware-fit analysis |
| `codegen` | Generate standalone `model.py`, `config.json`, `verify.py` |
| `schema` | Export the JSON Schema for `ArchitectureSpec` |
| `studio` | Launch Mold Studio browser/desktop server |
| `build` | End-to-end tokenizer -> shards -> pretrain -> export |
| `generate` | Generate text from a checkpoint, optionally with logprob/entropy table |
| `run` | Execute a declarative pipeline from `mold.yaml` |
| `collect` | Collect and curate corpora from HF Hub, Wikipedia, arXiv, Git, or URLs |
| `curate` | Clean local `.txt`, `.md`, `.jsonl`, `.parquet`, `.pdf` files |
| `tokenizer` | Train and inspect Byte-Level BPE tokenizers |
| `import-hf` | Import HF Llama/Qwen/Mistral/GPT-2 checkpoints |
| `posttrain` | Run LoRA or full SFT, DPO, or GRPO post-training |
| `eval` | Evaluate Perplexity, Bits-Per-Byte, MCQ accuracy, and regression diff |
| `export` | Export a checkpoint to Safetensors or GGUF v3 |

## Architecture and codegen

```bash
uv run mold presets
uv run mold analyze llama-150m --seq-len 2048 --batch-size 4
uv run mold codegen deepseek-mla-300m --out ./generated
uv run mold init ./my-llm --preset blank --name my-llm
uv run mold schema --help
```

## Studio

```bash
uv run mold studio
uv run mold studio --no-open --host 127.0.0.1 --port 8420
uv run mold studio ./my-llm/arch.json
uv run mold studio --preset blank
```

## Data collection and curation

```bash
# Hugging Face preset
uv run mold collect --source hf_dataset --preset tinystories --max-docs 500 --out ./datasets

# Korean Wikipedia
uv run mold collect --source wikipedia --lang ko --query "인공지능" --max-docs 30 --out ./datasets

# Local curation
uv run mold curate ./raw/*.parquet ./papers/*.pdf --out ./curated.parquet
```

`collect` defaults to `--max-mb 200.0` (allowed range 1 to 2048 MB) and runs curation by default. Use `--no-curate` to skip automatic filtering.

## Tokenizer

```bash
uv run mold tokenizer train --corpus ./curated.jsonl --vocab-size 8192 --out ./tokenizer
uv run mold tokenizer inspect ./tokenizer "생성형 언어 모델은"
```

## From-scratch build

```bash
uv run mold build llama-150m --out ./my-build --backend mlx_local --steps 60 --seq-len 128
uv run mold build ./my-llm/arch.json --out ./my-build --corpus ./curated.jsonl --vocab-size 8192 --steps 500
```

Backends: `pytorch_local` and `mlx_local`. Devices: `auto`, `cuda`, `mps`, `cpu`. Export formats: `f16`, `f32`, `q8_0`, `none`.

## Post-training

```bash
uv run mold import-hf ./local-llama --out ./imported
uv run mold posttrain ./my-build/run/checkpoint-final --method sft --steps 20 --lora-rank 8
uv run mold posttrain ./my-build/run/checkpoint-final --method dpo --steps 20 --data ./dpo.jsonl
uv run mold posttrain ./my-build/run/checkpoint-final --method grpo --steps 20 --group-size 4
```

Use `--chat-template` to save a Jinja2 chat template into the checkpoint.

## Evaluation, generation, and export

```bash
uv run mold eval ./my-build/run/checkpoint-final
uv run mold eval ./posttrained/checkpoint-final --compare ./my-build/run/checkpoint-final
uv run mold generate ./my-build/run/checkpoint-final --prompt "Transformers " --logprobs
uv run mold export ./my-build/run/checkpoint-final --format gguf_f16 --out ./exports
```

## Presets

| Preset | Layers | d_model | Total params | Active params | Context | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `blank` | 1 | 256 | 9.13M | 9.13M | 1024 | Minimal starter skeleton |
| `gpt2-124m` | 12 | 768 | 124.44M | 124.44M | 1024 | GPT-2 Small baseline |
| `llama-150m` | 20 | 768 | 151.03M | 151.03M | 2048 | GQA, RoPE, RMSNorm, QK-Norm, SwiGLU |
| `moe-300m` | 12 | 768 | 298.94M | 129.07M | 2048 | Sparse MoE, 8 routed top-2 + 1 shared |
| `deepseek-mla-300m` | 12 | 768 | 295.26M | 125.39M | 4096 | MLA + Sparse MoE |
| `hybrid-150m` | 16 | 768 | 152.23M | 152.23M | 4096 | 3:1 SSM + Attention hybrid |
