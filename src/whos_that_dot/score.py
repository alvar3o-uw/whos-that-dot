"""Compare the newest run with a rival that only knows where each player stands."""

import json
from pathlib import Path

import numpy as np
import torch

from . import clips, piles, places, stamp, train
from .accuracy import accuracy


def among(clip_scores, real, count):
    """Score player-games of the first players, who are the only guesses allowed."""
    kept = real < count
    return float(accuracy(clip_scores[kept][:, :, :count], real[kept]))


def run():
    folders = sorted(Path("runs").glob("*/"))
    if not folders:
        raise ValueError("No training run found. Run whos-that-dot train")
    folder = folders[-1]
    run = stamp.check(folder, "train")
    rules, cleaning = run.settings, run.parent.settings
    network, listed = train.load(folder)
    per_score = rules["clips_per_score"]
    chosen, real = [], []
    for _, game in piles.games(run.parent.outputs, "middle", cleaning):
        # Whole clips apart, so the clips never overlap.
        moments, players, _ = clips.cut(
            game, rules, cleaning["moments_per_second"], rules["clip_seconds"]
        )
        for place, player in enumerate(listed):
            first = moments[players == player][:per_score]
            if len(first) == per_score:
                chosen.append(first)
                real.append(place)
    first_players = min(rules["headline_players"], len(listed))
    real = np.array(real)
    if not (real < first_players).any():
        raise ValueError("No headline player has enough clips in the middle pile")

    moments = np.concatenate(chosen)
    shape = len(real), per_score, len(listed)
    with torch.no_grad():
        guesses = network(torch.from_numpy(moments)).numpy().reshape(shape)
    with np.load(folder / "places.npz") as saved:
        rivals = {
            feet: places.scores(moments, saved[str(feet)], feet).reshape(shape)
            for feet in rules["square_feet"]
        }
    by_feet = {feet: among(rivals[feet], real, first_players) for feet in rivals}
    best = max(by_feet, key=by_feet.get)

    result = {"square_feet": best, "headline_by_square_feet": by_feet}
    seconds = per_score * rules["clip_seconds"]
    print(f"Run {folder.name}, middle pile, {seconds} s per player-game")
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
