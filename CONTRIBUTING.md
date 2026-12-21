# Contributing to Mold

Thanks for considering a contribution. Bug reports, feature requests, documentation fixes, and pull requests are all welcome.

## Getting started

```bash
# Python workspace
uv sync --dev

# Studio frontend
cd apps/mold-studio
pnpm install
pnpm build
cd ../..

# Run the local Studio
uv run mold studio
```

Requirements: Python 3.11+, [uv](https://docs.astral.sh/uv/), Node.js 22+, and pnpm 10+ for the Studio frontend. The Tauri desktop shell additionally needs the [Tauri v2 prerequisites](https://v2.tauri.app/start/prerequisites/) for your platform.

## Before opening a pull request

Run the checks that match your changes:

```bash
# Python lint and tests
uv run ruff check packages tests
uv run pytest -q

# Studio frontend
cd apps/mold-studio && pnpm install --frozen-lockfile && pnpm build

# If you changed the Tauri shell
cd apps/mold-studio/src-tauri && cargo check
```

CI runs the Python suite on Ubuntu, macOS, and Windows, builds the Studio frontend, and runs `cargo check` for macOS and Windows.

## Guidelines

- Keep pull requests focused. Do not mix unrelated refactors with a bug fix or feature.
- Add or update tests for bug fixes and new behavior.
- Preserve the local-first behavior: Mold should keep working without external services unless a feature explicitly requires them.
- New Studio UI strings belong in `apps/mold-studio/src/i18n.tsx` and should include a Korean translation.
- Do not commit runtime artifacts, checkpoints, datasets, `.env` files, or credentials.
- Update the relevant docs under `docs/guides/` when behavior or commands change.
- By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).

## Reporting bugs and requesting features

Use the issue templates and include a minimal reproduction, your operating system, Python version, and relevant command or error output.

For security vulnerabilities, do not open a public issue. Follow [SECURITY.md](SECURITY.md) instead.

## Community

All participants are expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
