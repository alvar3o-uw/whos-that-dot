"""Train a network to tell which player a clip shows."""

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
FEATURES = 12


class Network(nn.Module):
    """Score every listed player for each clip."""

    def __init__(self, config, moments, players):
        super().__init__()
        self.use_ball = config.get("use_ball", True)
        width = config["width"]
        if config["design"] == "transformer":
            self.layers = Transformer(width, config["layers"], moments)
            found = width
        elif config["design"] == "convolution":
            self.layers = nn.Sequential(
                nn.Conv1d(FEATURES, width, 5, padding=2),
                nn.ReLU(),
                nn.Conv1d(width, width, 5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv1d(width, 2 * width, 5, stride=2, padding=2),
                nn.ReLU(),
            )
            found = 2 * width
        else:
            raise ValueError(f"Unknown design: {config['design']}")
        self.scores = nn.Sequential(nn.Dropout(0.2), nn.Linear(found, players))

    def forward(self, clips):
        inputs = features(clips, self.use_ball).transpose(1, 2)
        return self.scores(self.layers(inputs).mean(dim=2))


class Transformer(nn.Module):
    """Halve the moments, then let each one look at all the others."""

    def __init__(self, width, layers, moments):
        super().__init__()
        self.shorten = nn.Sequential(
            nn.Conv1d(FEATURES, width, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(width, width, 3, stride=2, padding=1),
            nn.GELU(),
        )
        # Learned marks that tell the network where in the clip a moment is.
        self.order = nn.Parameter(torch.randn(1, (moments + 1) // 2, width) * 0.02)
        layer = nn.TransformerEncoderLayer(
            width, 6, 2 * width, 0.1, batch_first=True, norm_first=True
        )
        self.compare = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, inputs):
        moments = self.shorten(inputs).transpose(1, 2)
        return self.compare(moments + self.order).transpose(1, 2)


def features(clips, use_ball=True):
    """Describe each moment by places, speeds and the gap between dot and ball."""
    if not use_ball:
        player = clips[..., :2]
        speeds = torch.diff(player, dim=1, prepend=player[:, :1])
        middle, spread = clips.new_tensor([27, 0]), clips.new_tensor([15, 12])
        zeros = torch.zeros_like(player)
        return torch.cat(
            [
                (player - middle) / spread,
                zeros,
                speeds,
                zeros,
                zeros,
                zeros[..., :1],
                speeds.norm(dim=-1, keepdim=True),
            ],
            dim=-1,
        )
    speeds = torch.diff(clips, dim=1, prepend=clips[:, :1])
    gap = clips[..., :2] - clips[..., 2:]
    # Feet to numbers near 1; feet per moment are already small.
    middle, spread = clips.new_tensor([27, 0] * 2), clips.new_tensor([15, 12] * 2)
    return torch.cat(
        [
            (clips - middle) / spread,
            speeds,
            gap / 15,
            gap.norm(dim=-1, keepdim=True) / 10,
            speeds[..., :2].norm(dim=-1, keepdim=True),
        ],
        dim=-1,
    )


def nudge(clips, use_ball=True):
    """Shift and stretch dot and ball together, with an inch of wobble."""
    shape = len(clips), 1, 2
    shift = 2 * torch.rand(shape, device=clips.device) - 1
    stretch = 1 + 0.06 * (torch.rand(shape, device=clips.device) - 0.5)
    wobble = 0.08 * torch.randn_like(clips)
    moved = clips * stretch.repeat(1, 1, 2) + shift.repeat(1, 1, 2) + wobble
    if not use_ball:
        moved[..., 2:] = 0
    return moved


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def rank(whole_clips, config):
    """List everyone with enough games and time, most seconds first, ties by ID.

    whole_clips holds each player's count of clips that don't overlap, per game.
    Every version counts the same length, so all of them get the same list.
    """
    totals = {}
    for player, counts in whole_clips.items():
        seconds = sum(counts) * config["list_clip_seconds"]
        if (
            len(counts) >= config["fewest_games"]
            and seconds >= config["fewest_minutes"] * 60
        ):
            totals[player] = seconds
    return sorted(totals, key=lambda player: (-totals[player], player))


def load(run):
    """Return a saved run's network and player list."""
    record = json.loads((run / "run.json").read_text())
    network = Network(record["settings"], record["moments"], len(record["players"]))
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
    steps, warm_up = config["steps"], config["steps"] / 30
    optimizer = torch.optim.AdamW(
        network.parameters(), config["learning_rate"], weight_decay=0.05
    )
    # Start gently, then shrink the steps so the network settles.
    pace = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1, (step + 1) / warm_up) * max(0.02, 1 - step / steps),
    )
    # Draw players with fewer clips a bit more often than their share.
    shares = 1 / torch.bincount(answers.cpu()).double().sqrt()
    edges = shares[answers.cpu()].cumsum(0)
    began = time.monotonic()
    for step in range(1, steps + 1):
        drawn = torch.rand(config["batch_size"], dtype=torch.double) * edges[-1]
        picks = torch.searchsorted(edges, drawn).to(answers.device)
        clips_now = inputs[picks]
        if config["nudge"]:
            clips_now = nudge(clips_now, config.get("use_ball", True))
        loss = nn.functional.cross_entropy(
            network(clips_now), answers[picks], label_smoothing=0.05
        )
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 1)
        optimizer.step()
        pace.step()
        if step % 500 == 0:
            seconds = time.monotonic() - began
            print(f"Step {step} of {steps}, loss {loss:.2f}, {seconds:.0f} s")
    return loss.item()


def run(version=None):
    snapshot = stamp.start(
        "train",
        [Path(__file__)]
        + [Path(module.__file__) for module in (clips, piles, places, stamp)],
        (CLEAN, "clean"),
        version,
    )
    config = snapshot["settings"]
    cleaning = stamp.settings("clean")
    rate = cleaning["moments_per_second"]
    # Nobody trains on a game a traded player played for his old team.
    traded = CLEAN / "traded.json"
    old = set(json.loads(traded.read_text())["games"])
    allowed = [path for path in snapshot["inputs"] if Path(path).stem not in old]
    list_rules = {
        **config,
        "clip_seconds": config["list_clip_seconds"],
        "use_ball": True,
    }
    train_piles = config.get("piles", ["training"])
    if not train_piles:
        raise ValueError("No training piles configured")
    opened, whole = [], defaultdict(list)
    for pile_name in train_piles:
        for path, game in piles.games(allowed, pile_name):
            _, players, _ = clips.cut(
                game, list_rules, rate, config["list_clip_seconds"]
            )
            for player, count in Counter(players.tolist()).items():
                whole[player].append(count)
            moments, players, _ = clips.cut(
                game, config, rate, config["training_step_seconds"]
            )
            opened.append((str(game["date"]), path, moments, players))
    listed = rank(whole, config)
    if not listed:
        raise ValueError("No player has enough training games and minutes")
    place = {player: i for i, player in enumerate(listed)}
    used = sorted(opened, key=lambda game: game[:2])[:: config["every_game"]]
    _, paths, found, labels = zip(*used, strict=True)
    labels = np.array([place.get(p, -1) for p in np.concatenate(labels).tolist()])
    chosen = labels >= 0
    where = device()
    moments, labels = np.concatenate(found)[chosen], labels[chosen]
    if config.get("scramble", False):
        moments = clips.scramble(moments, seed=config["random_start"])
    tables = {
        str(feet): places.count(moments, labels, len(listed), feet)
        for feet in config["square_feet"]
    }
    inputs = torch.from_numpy(moments).to(where)
    answers = torch.from_numpy(labels).to(where)
    print(
        f"Training {snapshot['version']} on {len(answers)} clips of "
        f"{len(listed)} players from {len(paths)} games, {len(old)} old-team games left out ({where.type})"
    )

    torch.manual_seed(config["random_start"])
    network = Network(config, moments.shape[1], len(listed)).to(where)
    print(f"{sum(weights.numel() for weights in network.parameters()):,} weights")
    began = time.monotonic()
    loss = fit(network, inputs, answers, config)
    seconds = round(time.monotonic() - began, 1)

    stamp_name = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    folder = Path("runs") / stamp_name
    suffix = 1
    while folder.exists():
        folder = Path("runs") / f"{stamp_name}-{suffix}"
        suffix += 1
    folder.mkdir(parents=True)
    weights, record = folder / "weights.pt", folder / "run.json"
    stood = folder / "places.npz"
    np.savez_compressed(stood, **tables)
    torch.save({k: v.cpu() for k, v in network.state_dict().items()}, weights)
    record.write_text(
        json.dumps(
            {
                "version": snapshot["version"],
                "moments": moments.shape[1],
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
        inputs=[*(path for _, path, *_ in opened), traded, CLEAN / "report.json"],
    )
    print(f"Saved {folder} after {seconds} s of training")
