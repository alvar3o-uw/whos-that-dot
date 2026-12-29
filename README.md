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

To go from the raw data to a first rough score, run these in order:

```sh
uv run whos-that-dot download  # about 5.2 GB, picks up where it stopped
uv run whos-that-dot clean     # saves up to 80 games as simple files
uv run whos-that-dot train     # trains a tiny network, about a minute on a Mac's GPU
uv run whos-that-dot score     # prints how often it names the right player
```

The choices behind each step, like the dates and clip length, are in `settings.toml`. If one changes, the next command stops and says which step to run again.
