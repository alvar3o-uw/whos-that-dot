# Command guide

Lightweight reference for running and verifying `whos-that-dot` from the terminal without touching real data or runs. Treat this as a map of commands, gotchas, and proof outputs — choose your own synthetic inputs and checks based on what changed.

## Safety and environment gotchas

- **Never run commands against real `data/` or `runs/` in the repo root** (multi-GB archive and multi-hour training runs). Run synthetic checks from a throwaway folder (`mktemp -d`) with its own `settings.toml`, using `uv run --project <repo> whos-that-dot ...` so `uv` uses the repo's environment while reading and writing inside the temp folder.
- **PyTorch sandbox crash:** `import torch` aborts with `Xbyak_aarch64::Error: internal error` inside Codex's and Claude's sandboxes (affecting `train`, `score`, and PyTorch tests). `download`, `clean`, and `compare` do not import PyTorch. Full `./check` runs cleanly in GitHub Actions or outside those sandboxes.
- **Stamp chain:** each step verifies `stamp.json` from its upstream step (`data/raw/` -> `data/clean/` -> `runs/<timestamp>/` -> `runs/comparison.json`). Changing `settings.toml`, inputs, or code makes downstream commands exit non-zero with a one-line message naming the step to rerun.
- **`compare` requires two baselines:** both `base` and `other-start` must be trained and scored before `compare` will run (their gap measures luck).

## Commands and proof outputs

- **`./check`** (run from repo root)
  - Runs 5 gates: `secrets`, `data`, `lint`, `build`, `tests`.
  - **Proof:** one `PASS` line per gate and exit 0.
- **`whos-that-dot download`**
  - Fetches and verifies `data/raw/archive.zip` and writes `data/raw/stamp.json`.
  - Skip in synthetic checks; instead build a tiny `data/raw/archive.zip` and stamp `data/raw/` via `whos_that_dot.stamp`.
- **`whos-that-dot clean`**
  - Reads `data/raw/archive.zip` and `[clean]` in `settings.toml`; writes `data/clean/<game_id>.npz`, `report.json`, `traded.json`, and `stamp.json`.
  - **Proof:** prints saved counts per pile (`training`, `middle`, `last`, `playoffs`) plus traded counts, and creates the `.npz` files + `data/clean/stamp.json`.
- **`whos-that-dot train [--version <name>]`**
  - Trains on `data/clean/` using `[train]` merged with `[versions.<name>]` (or `[choice].version` when `--version` is omitted).
  - **Proof:** prints `Training <version> on <N> clips of <P> players from <G> games...`, `<W> weights`, and `Saved runs/<timestamp> after <S> s of training`, and writes `runs/<timestamp>/weights.pt` + `stamp.json`.
- **`whos-that-dot score [--version <name> | --rehearse | --final | --from-release <dir>]`**
  - Default / `--version`: scores the newest run for `<name>` on the middle pile alongside the spots-only rival (`runs/<folder>/score.json`).
  - `--rehearse`: runs the full five-test report pipeline on the `middle` pile using `[rehearse]` runs without opening `last` or `playoffs`, writing `runs/rehearsal-report.json`.
  - `--final`: freezes settings, code, clean outputs, and the five `[final]` runs into `runs/final-freeze.json` first, scores `last`, `playoffs`, and traded old-team games once, and writes `runs/final-report.json`. A repeat call with unchanged inputs prints `Loaded saved report from runs/final-report.json`; mutating frozen inputs/code or removing `final-report.json` while `final-freeze.json` exists exits non-zero with a one-line refusal.
  - `--from-release <dir>`: verifies `checksums.txt`, loads the five Release `weights.pt` files, rebuilds the 1 ft spots-only rival from `data/clean/`, reproduces the five-test report into `runs/release-report.json`, and checks it against `final-report.json`.
  - **Proof:** prints the headline, full-list, and five-test summary lines and writes `score.json`, `rehearsal-report.json`, `final-freeze.json` + `final-report.json`, or `release-report.json`.
- **`whos-that-dot compare`**
  - Compares all scored versions against `base` and `other-start` and applies the fixed selection rule.
  - **Proof:** prints the comparison table (with 95% ranges when a non-baseline version is scored) and a `Pick:` line, and writes `runs/comparison.json`.
- **`whos-that-dot gif [--out <path>] [--from-release <dir>] [--game-index <n>]`**
  - Selects one `last`-pile play blind by rule (`game_index`-th game by `(date, game_id)`, highest-ranked top-100 player with a clean 10-player clip) and renders a 30 fps 90-second synced court GIF with live top-3 guesses from `final-1` (from `runs/final-freeze.json` or `--from-release <dir>`).
  - **Proof:** prints the selected game, player, 9 s guess, 90 s guess, and file size, and writes a looping multi-frame GIF.

## Synthetic temp-folder pointers

- **Zip layout and download stamp:** see `tests/test_clean.py` (`ROOT = "NBA-2025-26-all-Tracking/games"`, `<day>/<game_id>/tracking.jsonl.gz`, and `stamp.start("download", [Path(download.__file__), Path(stamp.__file__)])` + `stamp.write(...)`).
- **Fast tiny `settings.toml`:** see `SETTINGS` in `tests/conftest.py` (small `steps`, `width`, `layers`, `fewest_games = 1`, `fewest_minutes = 0`). Add the three `[clean]` keys `conftest.py` omits (`longest_gap_seconds`, `traded_old_games`, `traded_new_games` from the repo's `settings.toml`) when running `clean`, plus `[versions.other-start]` when running `compare`.
- **Minimum synthetic games:** `clean` expects at least one usable game in the `training` and `middle` date ranges; `train` and `score` need at least 2 players and enough moments per game for clips (e.g., 600 moments at 5 Hz = 2 minutes for 9 s clips).
- **Checking the stamp guard:** mutate a relevant setting in `settings.toml` (e.g., `longest_gap_seconds` or `steps`) or an upstream file, then run a downstream command — proof is a non-zero exit with a single-line error naming `whos-that-dot <step>`.
