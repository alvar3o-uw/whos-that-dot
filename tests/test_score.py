import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import made_up_game, wander

CALM, CIRCLING = wander(0), wander(2)
TRAINING = ("2026-03-20", made_up_game({7: CALM, 9: CIRCLING}))
# The first moment has no clock before it, so ten 45-moment clips end here.
TEN_CLIPS = 1 + 10 * 45


def call(command, status=0):
    result = subprocess.run(
        ["whos-that-dot", command], check=False, capture_output=True, text=True
    )
    assert result.returncode == status, result.stderr
    if status:
        assert len(result.stderr.splitlines()) == 1
    return result.stdout + result.stderr


def test_scores_only_listed_players_with_enough_clips(cleaned):
    short = wander(2, 1000)
    short[TEN_CLIPS - 1 :] = np.nan
    enough = wander(0, 1000)
    enough[TEN_CLIPS:] = np.nan
    cleaned(
        [
            TRAINING,
            # Player 3 isn't on the list, and this 9 is one moment short.
            ("2026-03-21", made_up_game({3: CALM, 9: short, 7: enough})),
            # Here 7 moves like 9, so only 9 is named right.
            ("2026-04-01", made_up_game({9: wander(2, 500), 7: wander(2, 1500)})),
            ("2026-04-02", made_up_game({7: CALM, 9: CIRCLING})),
        ]
    )
    call("train")
    output = call("score")
    assert output.count("\n") == 1
    assert "66.7%" in output
    assert "3 player-games" in output
    assert "chance 50%" in output
    assert "rough" in output.lower()
    [run] = Path("runs").iterdir()
    saved = json.loads((run / "score.json").read_text())
    assert saved == {"score": pytest.approx(2 / 3), "player_games": 3}


def test_uses_only_the_first_ten_clips(cleaned):
    changes = wander(2, 1000, 1200)
    changes[TEN_CLIPS:] = wander(0, 1000, 1200)[TEN_CLIPS:]
    cleaned([TRAINING, ("2026-03-21", made_up_game({9: changes}, 1200))])
    call("train")
    assert "100.0%" in call("score")


def test_scores_the_newest_run(cleaned):
    cleaned([TRAINING, ("2026-03-21", made_up_game({7: wander(0, 1000)}))])
    call("train")
    [run] = Path("runs").iterdir()
    Path("runs/2000-01-01-000000").mkdir()
    assert run.name in call("score")


def test_nobody_to_score(cleaned):
    cleaned([TRAINING, ("2026-03-21", made_up_game({3: CALM}))])
    call("train")
    assert "middle" in call("score", 1)


def test_no_run(cleaned):
    cleaned([TRAINING])
    assert call("score", 1).endswith("Run whos-that-dot train\n")


@pytest.mark.parametrize("change", ["setting", "weights", "game"])
def test_never_scores_stale_files(cleaned, change):
    paths = cleaned([TRAINING, ("2026-03-21", made_up_game({7: CALM}))])
    call("train")
    [run] = Path("runs").iterdir()
    if change == "setting":
        settings = Path("settings.toml")
        settings.write_text(
            settings.read_text().replace("clip_seconds = 9", "clip_seconds = 8")
        )
    else:
        stale = run / "weights.pt" if change == "weights" else paths[1]
        stale.write_bytes(b"changed")
    step = "clean" if change == "game" else "train"
    output = call("score", 1)
    assert output.endswith(f"Run whos-that-dot {step}\n")
    assert "%" not in output
    assert not (run / "score.json").exists()


def test_ignores_unlisted_middle_game(cleaned):
    _, game = cleaned([TRAINING, ("2026-03-21", TRAINING[1])])
    call("train")
    game.with_name("backup.npz").write_bytes(game.read_bytes())
    assert "2 player-games" in call("score")
