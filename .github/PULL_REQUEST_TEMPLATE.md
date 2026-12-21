## Summary

<!-- What does this change do, and why? -->

## Changes

<!-- List the main changes. -->

## Testing

<!-- Describe the checks you ran and their results. -->

- [ ] `uv run ruff check packages tests`
- [ ] `uv run pytest -q`
- [ ] `cd apps/mold-studio && pnpm build` (if frontend changes)
- [ ] `cd apps/mold-studio/src-tauri && cargo check` (if Tauri changes)

## Checklist

- [ ] Changes are focused and unrelated code was left untouched.
- [ ] Tests or docs were added or updated where needed.
- [ ] New UI strings include Korean translations in `apps/mold-studio/src/i18n.tsx`.
- [ ] No credentials, private datasets, or runtime artifacts are included.
