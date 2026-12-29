"""Train a tiny network to tell which player a clip shows."""

import json
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import clips, stamp

CLEAN = Path("data/clean")


class Network(nn.Module):
    """Score every listed player for each clip."""

    def __init__(self, size, players):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(10, size, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(size, size, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(size, 2 * size, 5, stride=2, padding=2),
            nn.ReLU(),
        )
        self.scores = nn.Linear(2 * size, players)

    def forward(self, clip):
        moved = torch.zeros_like(clip)
        moved[:, 1:] = clip[:, 1:] - clip[:, :-1]
        from_ball = clip[..., :2] - clip[..., 2:]
        # Feet to numbers near 1; feet per moment are already small.
        inputs = torch.cat([clip / 15, moved, from_ball / 15], dim=-1)
        return self.scores(self.layers(inputs.transpose(1, 2)).mean(dim=2))


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def games(first, last):
    """Yield the path and arrays of each cleaned game in a date range."""
    for path in sorted(CLEAN.glob("*.npz")):
        with np.load(path, allow_pickle=False) as file:
            if str(first) <= file["date"].item() <= str(last):
                yield path, dict(file)


def most_used(whole_clips, count):
    """List the players with the most clips that don't overlap, ties by ID."""
    ranked = sorted(whole_clips.items(), key=lambda item: (-item[1], item[0]))
    return [player for player, _ in ranked[:count]]


def load(run):
    """Return a saved run's network and player list."""
    record = json.loads((run / "run.json").read_text())
    network = Network(record["settings"]["network_size"], len(record["players"]))
    weights = torch.load(run / "weights.pt", map_location="cpu", weights_only=True)
    network.load_state_dict(weights)
    return network.eval(), record["players"]


def code_version():
    result = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() or "unknown"


def fit(network, inputs, answers, config):
    """Train for a fixed number of steps and return the last loss."""
    optimizer = torch.optim.AdamW(network.parameters(), config["learning_rate"])
    for _ in range(config["steps"]):
        picks = torch.randint(len(answers), (config["batch_size"],))
        picks = picks.to(answers.device)
        loss = nn.functional.cross_entropy(network(inputs[picks]), answers[picks])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def run():
    stamp.check(CLEAN, "clean")
    config = stamp.settings("train")
    cleaning = stamp.settings("clean")
    rate = cleaning["moments_per_second"]
    paths, found, labels, whole = [], [], [], Counter()
    for path, game in games(cleaning["training_first"], cleaning["training_last"]):
        paths.append(path)
        _, players, _ = clips.cut(game, config, rate, config["clip_seconds"])
        whole.update(players.tolist())
        moments, players, _ = clips.cut(
            game, config, rate, config["training_step_seconds"]
        )
        found.append(moments)
        labels.append(players)
    listed = most_used(whole, config["players"])
    if not listed:
        raise ValueError("No usable training clips. Run whos-that-dot clean")
    place = {player: i for i, player in enumerate(listed)}
    labels = np.array([place.get(p, -1) for p in np.concatenate(labels).tolist()])
    chosen = labels >= 0
    where = device()
    inputs = torch.from_numpy(np.concatenate(found)[chosen]).to(where)
    answers = torch.from_numpy(labels[chosen]).to(where)
    print(f"Training on {len(answers)} clips from {len(paths)} games ({where.type})")

    torch.manual_seed(config["random_start"])
    network = Network(config["network_size"], len(listed)).to(where)
    began = time.monotonic()
    loss = fit(network, inputs, answers, config)
    seconds = round(time.monotonic() - began, 1)

    folder = Path("runs") / datetime.now().strftime("%Y-%m-%d-%H%M%S")
    folder.mkdir(parents=True)
    weights, record = folder / "weights.pt", folder / "run.json"
    torch.save({k: v.cpu() for k, v in network.state_dict().items()}, weights)
    record.write_text(
        json.dumps(
            {
                "players": listed,
                "settings": config,
                "code_version": code_version(),
                "clips": len(answers),
                "loss": loss,
                "seconds": seconds,
            },
            indent=2,
        )
    )
    code = [Path(module.__file__) for module in (clips, stamp)]
    stamp.write(
        folder,
        "train",
        paths,
        [Path(__file__), *code],
        [weights, record],
        previous=(CLEAN, "clean"),
        used=config,
    )
    print(f"Saved {folder} after {seconds} s of training")
