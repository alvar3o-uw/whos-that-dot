# Who's That Dot?

[![check](https://github.com/alvar3o-uw/whos-that-dot/actions/workflows/check.yml/badge.svg)](https://github.com/alvar3o-uw/whos-that-dot/actions/workflows/check.yml)
[![release](https://img.shields.io/github/v/release/alvar3o-uw/whos-that-dot)](https://github.com/alvar3o-uw/whos-that-dot/releases/latest)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Can a neural network name an NBA player just from how his dot moves?

**Yes: 83.2% of the time across 100 players**, on games it had never seen. Guessing from favorite court spots alone gets 16.6%, and pure chance gets 1%. The next season, with no retraining, it still gets [64.2%](#a-season-later).

Every player on the court becomes a plain dot: no name, no number, no team. The network sees only 90 seconds of one dot and the ball (ten 9-second clips of live play), then guesses who it is.

![Who's That Dot demo 1 — Collin Gillespie](assets/demo.gif)

*Collin Gillespie, Apr 2, 2026. All 90 seconds, sped up, with the network's top three guesses updating live.*

![Who's That Dot demo 2 — Tobias Harris](assets/demo-2.gif)

*Tobias Harris, Apr 2, 2026. Both examples were picked by a fixed rule, without checking whether the network got them right: the first two locked games, and in each the highest-ranked top-100 player with a clean clip.*

## How it works

1. **Clean:** turn raw tracking files into one tidy file per game, with positions five times a second.
2. **Cut:** take 9-second clips of live play, keeping only one player's dot and the ball.
3. **Train:** a small transformer (~2.1 million weights) learns to match clips to players.
4. **Guess:** add up its scores over ten clips of the same player in one game, and pick the highest.

Games are split by date: the main results come from games played after every game it trained on. The code is Python and PyTorch, and everything was trained on an Apple M4 Mac.

## Final results (locked games)

Everything below comes from a single frozen run (`whos-that-dot score --final`) on games that stayed locked until the model and rules were final. Training used January 19 to April 1, 2026 (404 games, 324 players, 1,551,124 clips; 83 old-team games of traded players left out).

| Evaluation (90 s per player-game) | Network (3-start mean) | 95% range | 3-start spread | Spots-only rival (1 ft) | Pure chance |
|---|---:|---:|---:|---:|---:|
| **Last pile (Apr 2–12), first 100 players** (458 player-games, 86 games) | **83.2%** | 80.0% – 86.2% | 0.7 pts | 16.6% | 1.0% |
| Last pile (Apr 2–12), all 324 players (1,266 player-games) | 67.6% | 64.9% – 70.3% | 1.0 pts | 8.7% | 0.3% |
| **Playoffs, first 100 players** (740 player-games, 91 games) | **74.7%** | 71.9% – 77.3% | 2.8 pts | 16.2% | 1.0% |
| Playoffs, all 324 players (1,625 player-games) | 62.3% | 60.4% – 64.3% | 1.5 pts | 8.1% | 0.3% |

The **spots-only rival** counts how often each player stood in each 1 ft square of the court during training, then guesses from the same 90 seconds. Beating it by 66.6 points shows the network is not just memorizing favorite spots.

## Five honesty tests

Did the network learn how players move, or find a shortcut? These five tests were fixed before the test games were opened. Unless noted, they use the first 100 players.

| Test | Result | What it shows |
|---|---:|---|
| **1. Scrambled movement:** shuffle the moments inside each clip | Main network: **0.7%**<br>Trained on scrambled: **36.9%** | The order of movement carries most of the signal. |
| **2. Changed teams:** traded players, with their old-team games kept out of training (all 324 players) | Old team: **26.4%**<br>New team: **65.2%** | Some of it carries across teams, but team context helps a lot. |
| **3. Same role only:** guess only among players with the same starting role | **88.1%** | It does more than tell guards from centers. |
| **4. Remove the ball:** train without it | **64.2%** | His own path does most of the work; the ball adds 19.2 points. |
| **5. Margin of error:** resample the games 10,000 times, and train from 3 random starts | **80.0% – 86.2%** | The result doesn't hinge on a few games or a lucky start. |

<details>
<summary>Details for each test</summary>

- **Scrambled movement:** the dot and ball are shuffled together. The network trained on scrambled clips trails the main one by 46.5 points.
- **Changed teams:** 24 traded players, whose 83 old-team games were left out of all training. Old team: 130 player-games; new team: 92. Chance is 0.3%.
- **Same role only:** PG 83.3% (28 players), SG 87.2% (18), SF 95.9% (17), PF 89.5% (19), C 88.2% (15). Three bench-only players have no starting role and are left out. Chance within a role is 3.6%–6.7%.
- **Remove the ball:** the court is also turned using only the player's own dot, so the ball can't leak in.
- **Margin of error:** whole games are resampled. The three starts differ by 0.7 points.

</details>

## A season later

Does the network still know these players the next season? The same three networks, **with no retraining**, were scored once on 487 regular-season games from October 20 to December 29, 2026.

**Yes, but less well: 64.2%, down 19.0 points from 83.2% in April.** The rule was fixed before any score was seen: it counts as a yes only if the whole 95% range of the lead over the scrambled network (trained and tested on shuffled moments) is above zero.

| 2026–27 games (90 s per player-game) | First 100 players | All 324 players |
|---|---:|---:|
| **Network (3-start mean)** | **64.2%** (62.5% – 65.9%) | 45.6% (44.4% – 46.7%) |
| Scrambled network | 29.0% (27.3% – 30.7%) | 15.5% (14.6% – 16.4%) |
| **Lead over the scrambled network** | **35.2 pts** (33.3 – 37.1) | 30.1 pts (29.0 – 31.1) |
| Spots-only rival (1 ft) | 14.6% (13.2% – 16.0%) | 6.6% (6.0% – 7.2%) |
| Same network in April 2026 | 83.2% (80.0% – 86.2%) | 67.6% (64.9% – 70.3%) |
| Player-games (games) | 2,537 (484) | 7,062 (487) |

Brackets show 95% ranges. Two more looks at the first 100 players, neither used for the verdict:

- **Games with a new team are harder:** 48.1% (43.5% – 52.8%, 310 player-games) when the player's team isn't the one he last played for in 2025–26, against 66.4% (64.6% – 68.2%, 2,227) when it is. This is counted game by game, so a player traded this season can be in both.
- **No steady slide:** 64.9% in October, 63.9% in November, 64.2% in December.

<details>
<summary>How it was checked, and what to keep in mind</summary>

- **Check first:** these games came from a different source than the training games, so the April 2–12 games were first scored from that source too. They gave 82.8%, with all 458 player-games found. The new season stayed closed until that passed.
- **Recount:** separate code cut the clips again, reran the three networks and got the same guess for all 7,062 player-games.
- **Players it never saw are left out:** it can only name its 324 players. Others make up about 30% of this season's player-games of 8 minutes or more.
- **A slightly different mix:** 99 of the first 100 players appear, and some count for more or less of the score than in April, so the drop isn't only about time passing.
- **Wrong name tags:** the tracking feed sometimes swaps two teammates, which can count a right guess as wrong.
- **You can't rerun this part:** the 2026–27 files are private. The code is here (`clean-season` and `score-season`), and its tests use made-up games.

</details>

## How the network was chosen

The network is a 2-layer 1D convolution followed by a 4-layer transformer of width 240 (~2.1 million weights), trained for 12,000 steps (~2 hours per run on an Apple M4 GPU).

*Prototype note:* the transformer architecture came from an earlier rough prototype on this same season; it was rebuilt from scratch here, compared head-to-head against the older convolution design on the middle pile (March 21 to April 1) under a selection rule written down beforehand, and then evaluated once on the locked April 2–12 and playoff games.

| Version (scored on Mar 21–Apr 1) | 100 most-used players | All 247 players |
|---|---:|---:|
| Stand-in from early scaffold | 27.6% | 15.1% |
| Base: small transformer (1.1M weights, 6k steps) | 67.1% | 51.8% |
| Base from another random start | 67.9% | 52.6% |
| Old convolution design, same size and steps as base | 59.3% | 41.0% |
| 6-second clips in place of 9 | 67.1% | 48.1% |
| No random nudges to training clips | 66.5% | 54.9% |
| Bigger: 2.1M weights, 4 layers | 74.5% | 58.9% |
| **Bigger, trained for 12,000 steps (chosen)** | **78.8%** | **66.7%** |
| Rival that only knows where players stand (1 ft) | 17.3% | 10.7% |

*(These comparison runs happened before a cleaning fix that dropped stray out-of-place frames from February 3–19; all five final networks trained on the fixed games.)*

**Half the games:** training the chosen network on every second game (156 instead of 312, same players and steps) dropped it from 78.8% to 47.5% on the first 100 players (66.7% to 32.4% on all 247). More games matter a lot, though keeping the step count fixed means it also saw each clip twice as often.

## Limits

- **Team context still leaks in:** the changed-teams test drops from 65.2% to 26.4%, so part of the 83.2% headline reflects how a player moves within his current team's system.
- **It fades with time:** all training games are from the 2025–26 season, and the score falls from 83.2% to 64.2% [a season later](#a-season-later).
- **Short source games:** 39 of the 86 games in the April 2–12 pile have fewer than four periods in the raw tracking archive; they are kept because almost all players still reach 90 usable seconds.
- **90 seconds vs one play:** individual 9-second clips are noisy; the 83.2% headline aggregates ten non-overlapping 9-second clips per player-game.

## Reproduce it

[Install uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
uv sync --locked
./check
```

### Option 1: Reload the published Release weights (minutes, no GPU needed)

Download the assets from GitHub Release `v1.0.0` (all five `weights.pt` files, `players.json`, `settings.toml`, `final-freeze.json`, `final-report.json`, `comparison.json`, `versions.json`, and `checksums.txt`) into a folder such as `release-v1/`:

```sh
uv run whos-that-dot download
uv run whos-that-dot clean
uv run whos-that-dot score --from-release release-v1
uv run whos-that-dot gif --from-release release-v1 --out demo.gif
```

`score --from-release` verifies every SHA-256 digest in `checksums.txt`, rebuilds the 1 ft spots-only rival from `data/clean/`, reproduces all five tests on `last` (plus the 3-start and spots-only playoff scores), and checks the full report against `final-report.json`.

### Option 2: Train from scratch (~10.5 hours on an M4 Mac)

```sh
uv run whos-that-dot download                      # ~5.2 GB, resumes if stopped
uv run whos-that-dot clean                         # ~4.5 GB of cleaned games
uv run whos-that-dot train --version final-1
uv run whos-that-dot train --version final-2
uv run whos-that-dot train --version final-3
uv run whos-that-dot train --version final-no-ball
uv run whos-that-dot train --version final-scrambled
uv run whos-that-dot score --final                 # freezes rules and scores last + playoffs once
uv run whos-that-dot gif                           # renders assets/demo.gif
```

### Fresh-copy rerun

Verified in a fresh clone (`uv sync --locked` → `whos-that-dot clean` → Release reload → 3-start retrain from scratch):

- **Reload from Release:** `score --from-release` verified all 11 files in `checksums.txt`, rebuilt the 1 ft spots-only rival, and matched every field of `final-report.json`; `gif --from-release` remade the demo GIF (an earlier, shorter version; the two above were rendered later).
- **3-start retrain from scratch (`final-1`, `final-2`, `final-3` on M4 GPU):** landed at **83.2%** on the `last` pile first-100 headline (starts: 83.4%, 83.4%, 82.8%; spread 0.7 pts; all 324 players 67.6%; playoffs first-100 74.7%) — **inside the published 95% range (80.0% – 86.2%)**, reproducing the published results.

## Data and license

The code is under the [MIT License](LICENSE). The license does not cover the player tracking data, which is not included in this repo.

Data: NBA (NBA.com). The 2026-27 games were kindly shared for this project by [CourtSketch](https://courtsketch.com/tracking), an NBA tracking site.

This is a student project, not affiliated with or endorsed by the NBA.
