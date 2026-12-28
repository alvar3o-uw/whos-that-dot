import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import made_up_game

from whos_that_dot import stamp

T = np.arange(600)


def wander(radius, shift=0):
    """Roam the same area as everyone else, turning small circles of this radius."""
    middle = [10 + 8 * np.sin((T + shift) / 50), 8 * np.cos((T + shift) / 70)]
    turn = [radius * np.cos(T / 2), radius * np.sin(T / 2)]
    return (np.array(middle) + turn).T


CALM, CIRCLING = wander(0), wander(2)


def train(status=0):
    result = subprocess.run(
        ["whos-that-dot", "train"], check=False, capture_output=True, text=True
    )
    assert result.returncode == status, result.stderr
    if status:
        assert len(result.stderr.splitlines()) == 1
    return result.stdout + result.stderr


def test_learns_two_players_who_move_differently(cleaned):
    cleaned([("2026-01-19", made_up_game({7: CALM, 9: CIRCLING}))])
    output = train()
    [run] = Path("runs").iterdir()
    assert run.name in output
    stamp.check(run, "train")

    import torch

    from whos_that_dot.clips import cut
    from whos_that_dot.train import load

    fresh = made_up_game({9: wander(2, 1000), 7: wander(0, 1000)})
    network, players = load(run)
    rules = stamp.settings("train")
    clips, real, _ = cut(fresh, rules, 5, 9)
    with torch.no_grad():
        guesses = network(torch.from_numpy(clips)).argmax(1)
    assert [players[g] for g in guesses] == list(real)
    record = json.loads((run / "run.json").read_text())
    assert record["settings"]["steps"] == 60
    assert record["code_version"]


def test_uses_only_training_dates_and_the_most_used_players(cleaned):
    shorter = CALM.copy()
    shorter[300:] = np.nan
    training = made_up_game({9: CALM, 5: shorter, 7: CIRCLING, 6: CALM})
    middle = made_up_game({1: CALM, 2: CIRCLING})
    paths = cleaned([("2026-03-20", training), ("2026-03-21", middle)])
    train()
    [run] = Path("runs").iterdir()
    # 6, 7 and 9 tie on usable seconds; the two lowest IDs win.
    assert json.loads((run / "run.json").read_text())["players"] == [6, 7]
    inputs = json.loads((run / "stamp.json").read_text())["inputs"]
    assert list(inputs) == [str(paths[0])]


def test_refuses_to_train_without_training_games(cleaned):
    cleaned([("2026-03-21", made_up_game({7: CALM, 9: CIRCLING}))])
    assert "training" in train(1).lower()
    assert not Path("runs").exists()


def test_stale_games(cleaned):
    [path] = cleaned([("2026-01-19", made_up_game({7: CALM, 9: CIRCLING}))])
    path.write_bytes(b"changed")
    assert train(1).endswith("Run whos-that-dot clean\n")


@pytest.mark.parametrize("change", ["setting", "weights"])
def test_run_goes_stale(cleaned, change):
    cleaned([("2026-01-19", made_up_game({7: CALM, 9: CIRCLING}))])
    train()
    [run] = Path("runs").iterdir()
    if change == "setting":
        settings = Path("settings.toml")
        settings.write_text(
            settings.read_text().replace("clip_seconds = 9", "clip_seconds = 8")
        )
    else:
        (run / "weights.pt").write_bytes(b"changed")
    with pytest.raises(stamp.Stale, match="whos-that-dot train$"):
        stamp.check(run, "train")
