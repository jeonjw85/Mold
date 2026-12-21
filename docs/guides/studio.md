# Mold Studio Guide

Mold Studio is the local visual workspace for Mold. It runs in the browser at `http://127.0.0.1:8420` and can also be wrapped as a Tauri v2 desktop app.

The UI supports **English / Korean** and defaults to English. Use the language button in the top-right corner; the choice is stored in localStorage.

## Workspace map

| Group | Workspace | Purpose |
| --- | --- | --- |
| Design | **Compose** | Visual architecture editor with node canvas and Inspector |
| Design | **JSON** | Direct ArchitectureSpec IR editing with validation |
| Design | **PyTorch** | Generated `model.py`, `config.json`, `verify.py` and meta verification |
| Data | **Curator** | Automated collection, quality filtering, PII masking, deduplication |
| Data | **Tokens** | Byte-Level BPE tokenizer training and fertility inspection |
| Train | **Pretrain** | From-scratch training with live loss/loss charts and artifacts |
| Train | **Post-FT** | HF import, native LoRA / SFT / DPO / GRPO |
| Verify | **Eval** | Perplexity, BPB, MCQ accuracy, regression comparison |
| Verify | **Play** | Interactive generation with logprob, entropy, and top-5 candidates |

## Design tabs: Compose, JSON, PyTorch

All three tabs share the same `ArchitectureSpec` state.

- **Compose**: click nodes (Embedding, Stage/Block, Final Norm, LM Head) and edit values in the Inspector. Good for designing from a preset or `blank`.
- **JSON**: edit the IR as JSON, then click **Apply JSON**. Useful for bulk edits and copy/paste. `Reset` restores the current spec.
- **PyTorch**: read-only generated source code. Copy/download files or run **Verify Meta** to instantiate the model on `torch.device("meta")` with zero RAM.

Typical order inside Design: **Compose -> JSON (optional bulk edits) -> PyTorch (verify) -> Export model.py**. For full projects: **Data -> Design -> Train -> Verify**, with a short Compose/Verify loop when iterating on architecture.

## Curator

- Sources: HF Hub presets (TinyStories, FineWeb-Edu, Korean/English Wikipedia, Cosmopedia), Wikipedia Action API, arXiv, local Git repos, and public URLs.
- Auto-Curate applies quality filters, PII masking (`<EMAIL>`, `<PHONE>`, `<IP>`, `<RRN>`), exact dedup, and MinHash LSH near-dedup.
- **Max Documents** controls document count.
- **Max Total Size (MB)** controls the collection byte cap. Default is **200 MB**, allowed range is 1 to 2048 MB.
- Manual Curate mode is a sandbox for testing heuristics on dirty sample text.
- Collected datasets are saved under `.mold_studio_runs/datasets/` and appear in Pretrain's corpus dropdown.

## Tokens

Train a Byte-Level BPE tokenizer on the built-in EN/KO/Code corpus plus optional custom text. Inspect token boundaries, fertility, bytes per token, and character compression for English, Korean, and Python code.

## Pretrain

- **Local Smoke-Test Scale (2L, d=128)** preserves the mixer/FFN types of the configured architecture for quick local Mac validation.
- Uncheck it to train exact dimensions.
- Backends: PyTorch (MPS/CUDA/CPU) and Apple MLX (Apple Silicon).
- Training streams loss, learning rate, throughput, grad norm, samples, checkpoints, and exported artifacts.
- Export formats: Safetensors, GGUF F16.

## Eval and Playground

- **Eval**: Perplexity, Bits-Per-Byte, MCQ accuracy, and regression diff between checkpoints.
- **Play**: choose a checkpoint, set temperature, max new tokens, and Top-K. Click generated tokens to inspect probability, logprob, Shannon entropy, and top-5 candidates.
- Checkpoints can be exported to Safetensors, GGUF F16, or GGUF Q8_0 from the Playground sidebar.

## Export feedback

When exporting from the top bar (`Export model.py`) or the PyTorch file toolbar, a toast appears in the top-right showing the downloaded filename and telling you to check the Downloads folder. In the Tauri desktop shell, files are saved by the webview's default download behavior.

## Tauri desktop app

```bash
cd apps/mold-studio
pnpm tauri:dev
pnpm tauri:build
```

The desktop shell auto-starts `mold studio` on port `8420` if no backend is running. Vite must bind to `127.0.0.1:5173` to match Tauri's `devUrl`; this is configured in `vite.config.ts` with `host: "127.0.0.1"` and `strictPort: true`. If the Tauri window is blank, make sure the dev server is running and restart `pnpm tauri:dev`.

## Screenshots

![Compose](../assets/studio-compose.png)

![Pretrain](../assets/studio-pretrain.png)

![Playground](../assets/studio-playground.png)
