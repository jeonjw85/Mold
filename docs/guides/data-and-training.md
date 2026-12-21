# Data, Training & Evaluation

This guide covers the data and training lifecycle in Mold.

## 1. Collect data

Mold can collect corpora from Hugging Face datasets, Wikipedia, arXiv, Git repos, and public URLs.

```bash
uv run mold collect --source hf_dataset --preset ko-wikipedia --max-docs 500 --out ./datasets
uv run mold collect --source wikipedia --lang ko --query "인공지능" --max-docs 30 --out ./datasets
```

Relevant limits:

- `max_docs`: maximum number of collected documents.
- `max_mb`: cap on total collected text bytes. Default is **200 MB** in the CLI, runtime, and Studio. Allowed range is 1 to 2048 MB.
- `run_curator`: enabled by default.

Collected datasets are saved as JSONL with a `.meta.json` sidecar. In Studio they are stored under `.mold_studio_runs/datasets/`.

## 2. Curate data

Curation removes low-quality documents, masks PII, and removes exact and near-duplicates.

```bash
uv run mold curate ./raw/*.parquet ./papers/*.pdf --out ./curated.parquet
```

Supported inputs: `.txt`, `.md`, `.jsonl`, `.parquet`, `.pdf`.

Curation features:

- minimum character and alpha/Hangul ratio filters
- malformed/duplicate-line quality checks
- PII masking into `<EMAIL>`, `<PHONE>`, `<IP>`, `<RRN>`
- exact SHA-256 deduplication
- MinHash LSH near-deduplication with configurable Jaccard threshold

In Studio, Curator has both automatic collection and a manual curation sandbox. The studio settings use the same default 200 MB cap and expose it in the Auto-Collect form.

## 3. Tokenizer

Mold trains Byte-Level BPE tokenizers and reports fertility and compression.

```bash
uv run mold tokenizer train --corpus ./curated.jsonl --vocab-size 8192 --out ./tokenizer
uv run mold tokenizer inspect ./tokenizer "생성형 언어 모델은"
```

Studio's Tokens workspace also includes built-in EN/KO/Code sample text and a boundary inspector. For Korean corpora, prefer a larger vocabulary such as 8192 or 16384; small vocabularies can approach one token per character.

## 4. From-scratch pretraining

`mold build` runs tokenizer training, memmap shard creation, pretraining, and export in one command.

```bash
uv run mold build llama-150m --out ./my-build --backend mlx_local --steps 60 --seq-len 128
uv run mold build ./arch.json --out ./my-build --corpus ./curated.jsonl --vocab-size 8192 --steps 1000
```

Backends:

- `pytorch_local`: CUDA, Apple MPS, or CPU through PyTorch.
- `mlx_local`: native Apple Silicon MLX with PyTorch-compatible Safetensors checkpoint loading.

In Studio Pretrain:

- **Local Smoke-Test Scale (2L, d=128)** keeps mixer/FFN types and runs quickly on a laptop.
- Uncheck it to train the exact architecture dimensions.
- The default export produces a Safetensors bundle and a GGUF F16 file.
- Training runs in a background thread and reports live metrics, samples, checkpoints, and artifacts.

## 5. Post-training

Import open-weight checkpoints or continue from a Mold checkpoint.

```bash
uv run mold import-hf ./local-llama --out ./imported
uv run mold posttrain ./my-build/run/checkpoint-final --method sft --steps 20 --lora-rank 8
uv run mold posttrain ./my-build/run/checkpoint-final --method dpo --steps 20 --data ./dpo.jsonl
uv run mold posttrain ./my-build/run/checkpoint-final --method grpo --steps 20 --group-size 4
```

Supported methods: SFT with prompt masking, DPO, and GRPO/RLVR. LoRA adapters can be saved alongside a lossless merged checkpoint. `--lora-rank 0` switches to full fine-tuning.

## 6. Evaluation

```bash
uv run mold eval ./my-build/run/checkpoint-final
uv run mold eval ./posttrained/checkpoint-final --compare ./my-build/run/checkpoint-final
```

Reports include:

- cross-entropy loss and perplexity
- Bits-Per-Byte (vocab-independent)
- zero-shot log-likelihood MCQ accuracy

Regression diff compares Perplexity, Bits-Per-Byte, and MCQ accuracy against a base checkpoint.

## 7. Generation, logprobs, and export

```bash
uv run mold generate ./my-build/run/checkpoint-final --prompt "Transformers " --logprobs
uv run mold export ./my-build/run/checkpoint-final --format gguf_f16 --out ./exports
```

Formats: `safetensors`, `gguf_f16`, `gguf_f32`, `gguf_q8_0`. `--chat-template` can embed a Jinja2 template for llama.cpp-compatible chat models.

In Studio Playground, click any generated token to inspect probability, logprob, Shannon entropy, and top-5 candidates. Export a checkpoint from the sidebar or download the generated `model.py` from the top bar.

## Practical tips

- Start with the smoke scale to verify the full pipeline, then switch to exact scale.
- Increase corpus size and tokenizer vocabulary before increasing model parameters.
- Monitor Bits-Per-Byte when comparing models with different vocabulary sizes.
- Watch training and validation loss together to catch overfitting.
