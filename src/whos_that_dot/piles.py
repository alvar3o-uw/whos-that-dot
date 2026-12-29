from datetime import date
from itertools import combinations
from pathlib import Path

NAMES = ("training", "middle", "last", "playoffs")


def validate(config):
    for name in NAMES[:-1]:
        if config[name + "_first"] > config[name + "_last"]:
            raise ValueError(f"Invalid {name} date range")
    for a, b in combinations(NAMES[:-1], 2):
        if (
            config[a + "_first"] <= config[b + "_last"]
            and config[b + "_first"] <= config[a + "_last"]
        ):
            raise ValueError(f"{a} and {b} dates overlap")


def pile(number, day, config):
    if number.startswith(("004", "005")):
        return "playoffs"
    for name in NAMES[:-1]:
        if config[name + "_first"] <= day <= config[name + "_last"]:
            return name


def games(outputs, name, config):
    """Check access immediately, then read only the requested pile's arrays."""
    if name in ("last", "playoffs"):
        raise ValueError(f"{name} stays closed until the final scoring")
    if name not in NAMES:
        raise ValueError(f"Unknown pile: {name}")
    validate(config)

    def selected():
        import numpy as np

        for path in sorted(map(Path, outputs)):
            if path.suffix != ".npz":
                continue
            with np.load(path, allow_pickle=False) as file:
                day = date.fromisoformat(file["date"].item())
                if pile(file["game_id"].item(), day, config) == name:
                    yield path, dict(file)

    return selected()
