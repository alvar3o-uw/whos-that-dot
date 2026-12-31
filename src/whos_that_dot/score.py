"""Compare a version's newest run with a rival that only knows where each player stands."""

import json

import numpy as np
import torch

from . import clips, compare, piles, places, runs, stamp, train
from .accuracy import accuracy


def among(clip_scores, real, count):
    """Score player-games of the first players, who are the only guesses allowed."""
    kept = real < count
    return float(accuracy(clip_scores[kept][:, :, :count], real[kept]))


def named(clip_scores, listed):
    """Return the player ID with the highest total in each player-game."""
    return np.array(listed)[clip_scores.sum(axis=1).argmax(axis=1)].tolist()


def run(version=None):
    version = version or stamp.chosen()
    stamp.settings("train", version)
    folder, run = runs.find(version)
    rules, cleaning = run.settings, run.parent.settings
    if "middle" in rules.get("piles", ["training"]):
        raise ValueError(
            f"{version} trained on the middle pile; use score --final instead"
        )
    network, listed = train.load(folder)
    per_score = rules["clips_per_score"]
    chosen, real, numbers = [], [], []
    for path, game in piles.games(run.parent.outputs, "middle"):
        # Whole clips apart, so the clips never overlap.
        moments, players, _ = clips.cut(
            game, rules, cleaning["moments_per_second"], rules["clip_seconds"]
        )
        for place, player in enumerate(listed):
            first = moments[players == player][:per_score]
            if len(first) == per_score:
                chosen.append(first)
                real.append(place)
                numbers.append(path.stem)
    first_players = min(rules["headline_players"], len(listed))
    real = np.array(real)
    if not (real < first_players).any():
        raise ValueError("No headline player has enough clips in the middle pile")

    moments = np.concatenate(chosen)
    shape = len(real), per_score, len(listed)
    with torch.no_grad():
        parts = [network(part) for part in torch.from_numpy(moments).split(2048)]
    guesses = torch.cat(parts).numpy().reshape(shape)
    with np.load(folder / "places.npz") as saved:
        rivals = {
            feet: places.scores(moments, saved[str(feet)], feet).reshape(shape)
            for feet in rules["square_feet"]
        }
    by_feet = {feet: among(rivals[feet], real, first_players) for feet in rivals}
    best = max(by_feet, key=by_feet.get)

    first_guesses = named(guesses[:, :, :first_players], listed)
    result = {
        "made_from": compare.made_from(folder),
        "square_feet": best,
        "headline_by_square_feet": by_feet,
        "guesses": [
            {
                "game": number,
                "player": listed[place],
                "first": first if place < first_players else None,
                "all": of_all,
            }
            for number, place, first, of_all in zip(
                numbers,
                real.tolist(),
                first_guesses,
                named(guesses, listed),
                strict=True,
            )
        ],
    }
    seconds = per_score * rules["clip_seconds"]
    print(f"Run {folder.name}, {version}, middle pile, {seconds} s per player-game")
    for name, label, count in (
        ("headline", "First", first_players),
        ("whole_list", "All", len(listed)),
    ):
        scores = {
            "players": count,
            "player_games": int((real < count).sum()),
            "chance": 1 / count,
            "network": among(guesses, real, count),
            "spots_only": among(rivals[best], real, count),
        }
        result[name] = scores
        print(
            f"{label} {count} players ({scores['player_games']} player-games, "
            f"chance {scores['chance']:.1%}): network {scores['network']:.1%}, "
            f"spots-only rival {scores['spots_only']:.1%}"
        )
    tried = ", ".join(f"{feet} ft {share:.1%}" for feet, share in by_feet.items())
    print(f"The rival did best with {best} ft squares ({tried})")
    (folder / "score.json").write_text(json.dumps(result, indent=2))
