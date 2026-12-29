from dataclasses import dataclass

import numpy as np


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
    return gap.points > luck and gap.low > 0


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
