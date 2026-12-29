from pathlib import Path

import numpy as np
import pytest

from whos_that_dot import stamp

SETTINGS = """[download]
size = 1
[clean]
training_first = 2026-01-19
training_last = 2026-03-20
middle_first = 2026-03-21
middle_last = 2026-04-01
last_first = 2026-04-02
last_last = 2026-04-12
moments_per_second = 5
[train]
clip_seconds = 9
clips_per_score = 10
minimum_share_seen = 0.6
training_step_seconds = 3
players = 2
steps = 60
batch_size = 32
network_size = 8
learning_rate = 0.01
random_start = 1
"""


def made_up_game(tracks, moments=600):
    """One period with a running clock, the ball at (20, 0) and the given tracks."""
    return {
        "period": np.ones(moments, dtype=np.int32),
        "clock": (720 - np.arange(moments) / 5).astype(np.float32),
        "ball": np.tile(np.float32([20, 0]), (moments, 1)),
        "ball_seen": np.ones(moments, dtype=bool),
        "player_ids": np.array(list(tracks)),
        "team_ids": np.ones(len(tracks), dtype=np.int64),
        "players": np.stack(list(tracks.values())).astype(np.float32),
        "players_seen": np.ones((len(tracks), moments), dtype=bool),
    }


def wander(radius, shift=0, moments=600):
    """Roam the same area as everyone else, turning small circles of this radius."""
    t = np.arange(moments)
    middle = [10 + 8 * np.sin((t + shift) / 50), 8 * np.cos((t + shift) / 70)]
    turn = [radius * np.cos(t / 2), radius * np.sin(t / 2)]
    return (np.array(middle) + turn).T


@pytest.fixture
def cleaned(tmp_path, monkeypatch):
    """Save made-up games as `clean` would leave them, in an empty folder."""
    monkeypatch.chdir(tmp_path)
    Path("settings.toml").write_text(SETTINGS)
    raw, clean = Path("data/raw"), Path("data/clean")
    raw.mkdir(parents=True)
    clean.mkdir()
    (raw / "archive.zip").write_bytes(b"a")

    def save(games):
        paths = []
        for number, (day, game) in enumerate(games):
            paths.append(clean / f"{number:010}.npz")
            np.savez(paths[-1], game_id=f"{number:010}", date=day, **game)
        stamp.write(raw, stamp.start("download", []), [raw / "archive.zip"])
        stamp.write(clean, stamp.start("clean", [], (raw, "download")), paths)
        return paths

    return save
