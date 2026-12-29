"""Print how often the newest run names the right player on the middle pile."""

import json
from pathlib import Path

import numpy as np
import torch

from . import clips, stamp, train
from .accuracy import accuracy


def run():
    folders = sorted(Path("runs").glob("*/"))
    if not folders:
        raise ValueError("No training run found. Run whos-that-dot train")
    folder = folders[-1]
    run = stamp.check(folder, "train")
    rules, cleaning = run.settings, run.parent.settings
    network, listed = train.load(folder)
    chosen, real = [], []
    for _, game in train.games(
        run.parent.outputs, cleaning["middle_first"], cleaning["middle_last"]
    ):
        # Whole clips apart, so the clips never overlap.
        moments, players, _ = clips.cut(
            game, rules, cleaning["moments_per_second"], rules["clip_seconds"]
        )
        for place, player in enumerate(listed):
            first = moments[players == player][: rules["clips_per_score"]]
            if len(first) == rules["clips_per_score"]:
                chosen.append(first)
                real.append(place)
    if not real:
        raise ValueError("No listed player has enough clips in the middle pile")
    with torch.no_grad():
        guesses = network(torch.from_numpy(np.concatenate(chosen))).numpy()
    clip_scores = guesses.reshape(len(real), rules["clips_per_score"], len(listed))
    share = float(accuracy(clip_scores, np.array(real)))
    (folder / "score.json").write_text(
        json.dumps({"score": share, "player_games": len(real)}, indent=2)
    )
    seconds = rules["clips_per_score"] * rules["clip_seconds"]
    print(
        f"Rough score: {share:.1%} of {len(real)} player-games named right from "
        f"{seconds} s each (chance {1 / len(listed):.0%}, run {folder.name})"
    )
