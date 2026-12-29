import json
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


def games(outputs, name):
    """Yield the path and arrays of one pile's games, never opening the others.

    outputs are the files `clean` saved. Its report says which pile each game is in.
    """
    if name in ("last", "playoffs"):
        raise ValueError(f"{name} stays closed until the final scoring")
    if name not in NAMES:
        raise ValueError(f"Unknown pile: {name}")
    paths = {path.name: path for path in map(Path, outputs)}
    saved = json.loads(paths["report.json"].read_text())[name]["saved"]

    def selected():
        import numpy as np

        for number in sorted(saved):
            path = paths.get(f"{number}.npz")
            if path:
                with np.load(path, allow_pickle=False) as file:
                    yield path, dict(file)

    return selected()
