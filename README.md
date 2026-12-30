# Who's That Dot?

Can a neural network name an NBA player just from how his dot moves?

Every player on the court becomes a plain dot: no name, no number, no team. The network sees only the path of one dot and the ball, then guesses who it is.

## Status

In progress. From 90 seconds of movement, the network names 78.8% of the 100 most-used players correctly. Guessing only from where players stand gets 17.3%, and pure chance is 1%.

That score comes from the games used to choose the network, so it's probably a little too good. The honest number will come from games that are still locked.

Still to come:

- the final score on the locked games
- tests of whether it knows the player, or only his team and his usual spots
- a short demo

## Data

Player tracking data comes from NBA.com. This is a student project, not affiliated with or endorsed by the NBA.

## Run locally

[Install uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```sh
uv sync
uv run whos-that-dot --help
./check
```

To go from the raw data to a score, run these in order:

```sh
uv run whos-that-dot download  # about 5.2 GB, picks up where it stopped
uv run whos-that-dot clean     # saves every usable game as a simple file, about 4.5 GB
uv run whos-that-dot train     # trains the chosen network, about 2 hours on an M4 Mac
uv run whos-that-dot score     # compares it with a rival that only knows where players stand
```

The choices behind each step, like the dates and clip length, are in `settings.toml`. If one changes, the next command stops and says which step to run again.

To try another version from that file, name it in both commands. `compare` then shows every version you've scored. It needs `base` and `other-start` first.

```sh
uv run whos-that-dot train --version base
uv run whos-that-dot score --version base
uv run whos-that-dot compare
```

## How the test stays fair

- **Games are split by date.** The network learns from January 19 to March 20 and is compared on March 21 to April 1. April 2 to 12 and the playoffs stay locked until the final test.
- **Old teams are left out.** Every game a traded player played for his old team stays out of training, for everyone. That list comes from who played for which team up to April 1, so it uses line-ups from the comparison games, but never their movement.
- **The rival sets the bar.** It only knows how often each player stood in each square of the court. It guesses from the same 90 seconds as the network.
- **Some games are cut short.** In 39 of the 86 games from April 2 to 12, the tracking data has fewer than four periods. They're kept, because most players still have 90 usable seconds.

## How the network was chosen

The first network here was a one-minute stand-in, built to prove that every step works. The new one is a small transformer, a design that lets each moment of a clip look at all the others. It came from an earlier rough test, and was rebuilt here and compared with the old design.

The list of versions and the rule for picking one were written down before any of them ran. Each was scored on the same games, March 21 to April 1:

| Version | 100 most-used players | All 247 players |
|---|---|---|
| Stand-in from before | 27.6% | 15.1% |
| Base: small transformer | 67.1% | 51.8% |
| Base from another random start | 67.9% | 52.6% |
| Old design, same size and training as the base | 59.3% | 41.0% |
| 6-second clips in place of 9 | 67.1% | 48.1% |
| No random nudges to the training clips | 66.5% | 54.9% |
| Bigger: about 2.1 million weights in place of 1.1 million | 74.5% | 58.9% |
| **Bigger, trained for twice as many steps (chosen)** | **78.8%** | **66.7%** |
| Rival that only knows where players stand | 17.3% | 10.7% |

These scores came before a fix to the cleaning step, which now drops stray frames that made players jump away and back (mostly games from February 3 to 19). The final networks will train on the fixed games.

- **The rule:** a version wins only if its lead on the 100 most-used players is larger than the gap between the two random starts (0.8 points), and stays above zero when whole games are resampled 10,000 times. The bigger network led the base by 7.0 points (95% range 4.0 to 9.9). Training it longer added 4.3 more (95% range 1.0 to 7.6).
- **What didn't win:** shorter clips and no nudges were too close to the base to call. Training without nudges did better on all 247 players, but the first column decides, as written down beforehand.
- **What wasn't tested:** a gentle start to training, drawing less-seen players more often and slightly softened answers are common training choices. Every version except the stand-in used them, so their effect isn't known.

### Half the games

The chosen network was also trained on every second game: 156 in place of 312, with the same players and the same number of steps. It fell from 78.8% to 47.5% on the 100 most-used players, and from 66.7% to 32.4% on all 247.

So more games seem to matter a lot. But with the same number of steps, it saw each clip about twice as often and may have started to memorize them. This test can't say how much of the drop comes from that.
