"""Compare scored versions by a rule fixed before any of them ran."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import runs, stamp

# The base from two random starts: their gap shows how much is luck.
BASES = ["base", "other-start"]
HALF = "half-games"


@dataclass
class Gap:
    points: float
    low: float
    high: float
    player_games: int
    games: int


def lead(new, olds):
    """Measure the shared player-game lead and its whole-game 95% range."""
    shared = set(new)
    for old in olds:
        shared.intersection_update(old)
    if not shared:
        raise ValueError("No shared player-games")

    totals = {}
    counts = {}
    for key in shared:
        game, _ = key
        average = sum(old[key] for old in olds) / len(olds)
        totals[game] = totals.get(game, 0) + new[key] - average
        counts[game] = counts.get(game, 0) + 1

    games = sorted(totals, key=repr)
    gains = np.array([totals[game] for game in games])
    sizes = np.array([counts[game] for game in games])
    rng = np.random.default_rng(42)
    draws = rng.integers(len(games), size=(10_000, len(games)))
    means = gains[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return Gap(sum(totals.values()) / len(shared), low, high, len(shared), len(games))


def luck(base, other):
    """Measure the absolute difference between base starts."""
    return abs(lead(base, [other]).points)


def beats(gap, luck):
    """Require a lead beyond luck and a range strictly above zero."""
    return bool(gap.points > luck and gap.low > 0)


def helped(results, names, base_names):
    """List completed versions that beat the combined base runs."""
    bases = [results[name] for name in base_names]
    noise = luck(*bases)
    return [
        name
        for name in names
        if name in results and beats(lead(results[name], bases), noise)
    ]


def pick(results, order, base_names):
    """Keep the current pick until a challenger beats it."""
    bases = [results[name] for name in base_names]
    noise = luck(*bases)
    best = base_names[0]
    for name in order:
        if name not in results:
            continue
        olds = bases if best == base_names[0] else [results[best]]
        if beats(lead(results[name], olds), noise):
            best = name
    return best


def scored(version):
    """Read a version's saved scores, or stop with the command that makes them."""
    folder, _ = runs.find(version)
    path = folder / "score.json"
    if not path.exists():
        command = stamp.rerun("score", version)
        raise ValueError(f"{version} has no scores. Run whos-that-dot {command}")
    return json.loads(path.read_text())


def run():
    names = stamp.versions()
    ready = [name for name in names if name in BASES or runs.newest(name)]
    scores = {name: scored(name) for name in ready}
    results = {
        name: {
            (guess["game"], guess["player"]): guess["first"] == guess["player"]
            for guess in score["guesses"]
            if guess["first"] is not None
        }
        for name, score in scores.items()
    }
    bases = [results[name] for name in BASES]
    noise = luck(*bases)
    order = [name for name in ready if name not in (*BASES, HALF)]
    better = helped(results, order, BASES)
    best = pick(results, order, BASES)

    print(f"Two starts of the base differ by {noise:.1%} on the first players")
    print(f"{'version':<16}{'first':>7}{'rival':>7}{'all':>7}  lead over the base")
    rows = {}
    for name in ready:
        headline, whole = scores[name]["headline"], scores[name]["whole_list"]
        rows[name] = row = {
            "network": headline["network"],
            "spots_only": headline["spots_only"],
            "whole_list": whole["network"],
            "beats_base": name in better,
        }
        line = (
            f"{name:<16}{row['network']:>7.1%}{row['spots_only']:>7.1%}"
            f"{row['whole_list']:>7.1%}"
        )
        if name in order:
            gap = lead(results[name], bases)
            row |= {
                "lead": gap.points,
                "low": gap.low,
                "high": gap.high,
                "player_games": gap.player_games,
            }
            line += f"  {gap.points:+.1%} ({gap.low:+.1%} to {gap.high:+.1%})"
            line += ", beats it" * row["beats_base"]
        print(line)
    waiting = [name for name in names if name not in ready]
    if waiting:
        print(f"Not trained yet: {', '.join(waiting)}")
    print(f"Pick: {best}")
    table = {"luck": noise, "pick": best, "versions": rows}
    if HALF in ready:
        gap = lead(results[best], [results[HALF]])
        table["all_games_over_half"] = asdict(gap) | {"beats": beats(gap, noise)}
        print(
            f"All games over half the games: {gap.points:+.1%} "
            f"({gap.low:+.1%} to {gap.high:+.1%})"
        )
    Path("runs/comparison.json").write_text(json.dumps(table, indent=2))
