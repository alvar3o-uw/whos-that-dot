"""Train a tiny network to tell which player a clip shows."""

import json
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import clips, piles, places, stamp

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


def rank(whole_clips, config):
    """List everyone with enough games and time, most seconds first, ties by ID.

    whole_clips holds each player's count of clips that don't overlap, per game.
    """
    totals = {}
    for player, counts in whole_clips.items():
        seconds = sum(counts) * config["clip_seconds"]
        if (
            len(counts) >= config["fewest_games"]
            and seconds >= config["fewest_minutes"] * 60
        ):
            totals[player] = seconds
    return sorted(totals, key=lambda player: (-totals[player], player))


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
    snapshot = stamp.start(
        "train",
        [Path(__file__)]
        + [Path(module.__file__) for module in (clips, piles, places, stamp)],
        (CLEAN, "clean"),
    )
    config = snapshot["settings"]
    cleaning = stamp.settings("clean")
    rate = cleaning["moments_per_second"]
    # Nobody trains on a game a traded player played for his old team.
    traded = CLEAN / "traded.json"
    old = set(json.loads(traded.read_text())["games"])
    allowed = [path for path in snapshot["inputs"] if Path(path).stem not in old]
    paths, found, labels, whole = [], [], [], defaultdict(list)
    for path, game in piles.games(allowed, "training"):
        paths.append(path)
        _, players, _ = clips.cut(game, config, rate, config["clip_seconds"])
        for player, count in Counter(players.tolist()).items():
            whole[player].append(count)
        moments, players, _ = clips.cut(
            game, config, rate, config["training_step_seconds"]
        )
        found.append(moments)
        labels.append(players)
    listed = rank(whole, config)
    if not listed:
        raise ValueError("No player has enough training games and minutes")
    place = {player: i for i, player in enumerate(listed)}
    labels = np.array([place.get(p, -1) for p in np.concatenate(labels).tolist()])
    chosen = labels >= 0
    where = device()
    moments, labels = np.concatenate(found)[chosen], labels[chosen]
    tables = {
        str(feet): places.count(moments, labels, len(listed), feet)
        for feet in config["square_feet"]
    }
    inputs = torch.from_numpy(moments).to(where)
    answers = torch.from_numpy(labels).to(where)
    print(
        f"Training on {len(answers)} clips of {len(listed)} players from "
        f"{len(paths)} games, {len(old)} old-team games left out ({where.type})"
    )

    torch.manual_seed(config["random_start"])
    network = Network(config["network_size"], len(listed)).to(where)
    began = time.monotonic()
    loss = fit(network, inputs, answers, config)
    seconds = round(time.monotonic() - began, 1)

    folder = Path("runs") / datetime.now().strftime("%Y-%m-%d-%H%M%S")
    folder.mkdir(parents=True)
    weights, record = folder / "weights.pt", folder / "run.json"
    stood = folder / "places.npz"
    np.savez_compressed(stood, **tables)
    torch.save({k: v.cpu() for k, v in network.state_dict().items()}, weights)
    record.write_text(
        json.dumps(
            {
                "players": listed,
                "games": [path.stem for path in paths],
                "settings": config,
                "code_version": code_version(),
                "clips": len(answers),
                "loss": loss,
                "seconds": seconds,
            },
            indent=2,
        )
    )
    stamp.write(
        folder,
        snapshot,
        [weights, record, stood],
        inputs=[*paths, traded, CLEAN / "report.json"],
    )
    print(f"Saved {folder} after {seconds} s of training")
