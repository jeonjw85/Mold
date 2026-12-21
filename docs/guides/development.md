# Development

## Repository layout

```text
Mold/
├── apps/
│   └── mold-studio/          # React 19 + Vite + React Flow IDE
│       └── src-tauri/        # Tauri v2 desktop shell
├── packages/
│   ├── mold-core/            # IR, presets, analyzer, codegen
│   ├── mold-runtime/         # Data, tokenizer, training, post-training, eval, export
│   ├── mold-server/          # FastAPI backend
│   └── mold-cli/             # Typer CLI
├── docs/                     # Guides and assets
└── tests/                    # Pytest suite
```

## Python development

```bash
uv sync --dev
uv run ruff check packages tests
uv run pytest -v
```

Useful targeted test files:

```bash
uv run pytest tests/test_ir_and_presets.py tests/test_server_api.py -q
uv run pytest tests/test_analyzer_math.py tests/test_codegen_meta_verify.py -q
```

The Python CI runs on Ubuntu and macOS with Python 3.12 through `uv`.

## Frontend development

```bash
cd apps/mold-studio
pnpm install
pnpm dev        # Vite dev server at http://127.0.0.1:5173
pnpm build      # tsc -b && vite build
```

Mold Studio UI keys are in `src/i18n.tsx`. Add new UI strings with `t("English key")` and provide a Korean translation.

The backend is expected on `127.0.0.1:8420`. Vite proxies `/api` requests there in dev mode.

## Tauri desktop development

```bash
cd apps/mold-studio
pnpm tauri:dev
pnpm tauri:build
```

Tauri uses `devUrl: http://127.0.0.1:5173`. `vite.config.ts` explicitly sets `host: "127.0.0.1"` and `strictPort: true` so the dev server binds IPv4 and fails loudly on port conflicts. If the desktop window is blank, confirm Vite is running on `127.0.0.1:5173` and restart `pnpm tauri:dev`.

Release bundles are written under `src-tauri/target/release/bundle/` (`.app`, `.dmg`, or platform equivalents).

## CI

`.github/workflows/ci.yml` runs three jobs:

- Python: `ruff check packages tests` and `uv run pytest -v` on Ubuntu, macOS, and Windows
- Studio frontend: `pnpm install --frozen-lockfile && pnpm build`
- Tauri desktop check: frontend build plus `cargo check` on macOS and Windows

`.github/workflows/release.yml` runs on `v*` tags. It builds the Python wheels/sdists, the macOS Tauri app, and the Windows NSIS installer, then creates or updates the GitHub Release with the DMG, zipped `.app`, Windows `.exe`, packages, and `SHA256SUMS.txt`.

```bash
# Example: trigger a release build
git tag v0.2.0
git push origin v0.2.0
```

## Documentation

- `README.md`: project overview and quick links
- `docs/guides/`: user and developer guides
- `docs/architecture.md`: system internals and package design
- `docs/assets/`: logo and Studio screenshots
