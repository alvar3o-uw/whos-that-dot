# Who's That Dot?

Can a neural network name an NBA player just from how his dot moves?

Every player on the court becomes a plain dot: no name, no number, no team. The network sees only the path of one dot and the ball, then guesses who it is.

## Status

Just started. The first version will have:

- a script that downloads the tracking data (the data itself won't be stored here)
- the training code, made to run on a laptop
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
uv run whos-that-dot train     # trains a tiny network, about a minute on a Mac's GPU
uv run whos-that-dot score     # compares it with a rival that only knows where players stand
```

The choices behind each step, like the dates and clip length, are in `settings.toml`. If one changes, the next command stops and says which step to run again.

## How the test stays fair

- **Games are split by date.** The network learns from January 19 to March 20 and is compared on March 21 to April 1. April 2 to 12 and the playoffs stay locked until the final test.
- **Traded players can't be named by their old team.** Every game a traded player played for his old team is left out of training, for everyone. That list comes from who played for which team up to April 1, so it uses line-ups from the comparison games, but never their movement.
- **The rival sets the bar.** It only knows how often each player stood in each square of the court. It guesses from the same 90 seconds as the network.
- **Some games are cut short.** In 39 of the 86 games from April 2 to 12, the tracking data has fewer than four periods. They're kept, because most players still have 90 usable seconds.
