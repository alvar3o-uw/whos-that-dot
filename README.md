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
