# whos-that-dot

Instructions for coding agents in this repo. Only the exact commands and the gotchas.

## Commands

- **Everything:** `./check` (secret scan, lint, build, tests). One `PASS` or `FAIL` line per gate. Run it before each commit.
- **Lint:** `uv run --locked ruff check && uv run --locked ruff format --check`
- **Build:** `uv lock --check && uv build`
- **Tests:** `uv run --locked pytest`
- **Run locally:** `uv run whos-that-dot --help`
- **Command guide (synthetic verification & proof outputs):** `docs/command-guide.md`

## Gotchas

None yet. Add one only after a mistake repeats.
