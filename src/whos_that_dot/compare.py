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

    def __str__(self):
        return f"{self.points:+.1%} ({self.low:+.1%} to {self.high:+.1%})"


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
    return Gap(
        sum(totals.values()) / len(shared),
        float(low),
        float(high),
        len(shared),
        len(games),
    )


def luck(base, other):
    """Measure the absolute difference between base starts."""
    return abs(lead(base, [other]).points)


def beats(gap, luck):
    """Require a lead beyond luck and a range strictly above zero."""
    return bool(gap.points > luck and gap.low > 0)


@dataclass
class Step:
    name: str
    against: str
    gap: Gap
    beats: bool


def pick(results, order, base_names):
    """Keep the current pick until a challenger beats it, and list each step."""
    bases = [results[name] for name in base_names]
    noise = luck(*bases)
    best, steps = base_names[0], []
    for name in order:
        if name not in results:
            continue
        olds = bases if best == base_names[0] else [results[best]]
        gap = lead(results[name], olds)
        steps.append(Step(name, best, gap, beats(gap, noise)))
        if steps[-1].beats:
            best = name
    return best, steps


def made_from(folder):
    """Fingerprint the run and the code behind a score."""
    code = [Path(__file__).with_name(name) for name in ("score.py", "accuracy.py")]
    return [stamp.fingerprint(path) for path in (folder / "stamp.json", *code)]


def right(score, key):
    """Say for each player-game whether its guess named the real player."""
    return {
        (guess["game"], guess["player"]): guess[key] == guess["player"]
        for guess in score["guesses"]
        if guess[key] is not None
    }


def scored(version):
    """Read a version's scores and player list, or stop with the command to run."""
    folder, _ = runs.find(version)
    path = folder / "score.json"
    score = json.loads(path.read_text()) if path.exists() else {}
    fits = score.get("made_from") == made_from(folder)
    for name, key in (("headline", "first"), ("whole_list", "all")):
        if fits:
            answers = right(score, key).values()
            share = sum(answers) / len(answers)
            fits = abs(score[name]["network"] - share) < 1e-9
    if not fits:
        command = stamp.rerun("score", version)
        raise ValueError(
            f"{version} scores missing or changed. Run whos-that-dot {command}"
        )
    return score, json.loads((folder / "run.json").read_text())["players"]


def run():
    names = [
        name
        for name in stamp.versions()
        if "middle" not in stamp.settings("train", name).get("piles", ["training"])
        and not name.startswith("rehearse-")
    ]
    ready = [name for name in names if name in BASES or runs.newest(name)]
    scores, lists = {}, {}
    for name in ready:
        scores[name], lists[name] = scored(name)
        first = scores[name]["headline"]["players"]
        if (lists[name], first) != (
            lists["base"],
            scores["base"]["headline"]["players"],
        ):
            raise ValueError(f"{name} has another player list than base")
    results = {name: right(score, "first") for name, score in scores.items()}
    bases = [results[name] for name in BASES]
    noise = luck(*bases)
    order = [name for name in ready if name not in (*BASES, HALF)]
    best, steps = pick(results, order, BASES)

    print(f"Two starts of the base differ by {noise:.1%} on the first players")
    print(f"{'version':<16}{'first':>7}{'rival':>7}{'all':>7}  lead over the base")
    rows = {}
    for name in ready:
        headline, whole = scores[name]["headline"], scores[name]["whole_list"]
        rows[name] = row = {
            "network": headline["network"],
            "spots_only": headline["spots_only"],
            "whole_list": whole["network"],
            "beats_base": False,
        }
        line = (
            f"{name:<16}{row['network']:>7.1%}{row['spots_only']:>7.1%}"
            f"{row['whole_list']:>7.1%}"
        )
        if name in order:
            gap = lead(results[name], bases)
            row |= {
                "beats_base": beats(gap, noise),
                "lead": gap.points,
                "low": gap.low,
                "high": gap.high,
                "player_games": gap.player_games,
            }
            line += f"  {gap}"
            line += ", beats it" * row["beats_base"]
        print(line)
    waiting = [name for name in names if name not in ready]
    if waiting:
        print(f"Not trained yet: {', '.join(waiting)}")
    for step in steps:
        if step.against != "base":
            verdict = "beats it" if step.beats else "not enough"
            print(f"{step.name} over {step.against}: {step.gap}, {verdict}")
    print(f"Pick: {best}")
    table = {"luck": noise, "pick": best, "versions": rows}
    table["steps"] = [asdict(step) for step in steps]
    if HALF in ready:
        gap = lead(results[best], [results[HALF]])
        table["all_games_over_half"] = asdict(gap) | {"beats": beats(gap, noise)}
        print(f"All games over half the games: {gap}")
    Path("runs/comparison.json").write_text(json.dumps(table, indent=2))
