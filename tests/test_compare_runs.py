import json
import subprocess
from pathlib import Path

import pytest
from conftest import made_up_game, wander

from whos_that_dot import stamp

MORE_VERSIONS = """
[versions.other-start]
random_start = 2
[versions.half-games]
every_game = 2
"""


def compare(status=0):
    result = subprocess.run(
        ["whos-that-dot", "compare"], check=False, capture_output=True, text=True
    )
    assert result.returncode == status, result.stderr
    return result.stdout + result.stderr


@pytest.fixture
def scored(cleaned):
    """Save a scored run that named the first few of ten players in each game."""
    cleaned([("2026-03-20", made_up_game({7: wander(0)}))])
    settings = Path("settings.toml")
    settings.write_text(settings.read_text() + MORE_VERSIONS)

    def save(version, right, time="2026-01-01-000000", extra=()):
        run = Path(f"runs/{time}-{version}")
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"version": version}))
        guesses = [
            {"game": game, "player": player, "first": named, "all": named}
            for game in ("a", "b", "c")
            for player in range(10)
            for named in [player if player < right else -1]
        ]
        # Player 99 isn't among the first players, so he never counts.
        guesses.append({"game": "a", "player": 99, "first": None, "all": 99})
        share = {"network": right / 10, "spots_only": 0.1}
        scores = {"headline": share, "whole_list": share}
        scores["guesses"] = [*guesses, *extra]
        (run / "score.json").write_text(json.dumps(scores))
        previous = Path("data/clean"), "clean"
        stamp.write(
            run, stamp.start("train", [], previous, version), [run / "run.json"]
        )
        return run

    return save


def test_picks_by_the_rule(scored):
    scored("base", 3)
    scored("other-start", 5)
    scored("shorter", 6)
    # The bases average 4 of 10 and differ by 2, so 6 isn't enough and 7 is.
    scored("nudged", 7)
    scored("half-games", 4)
    output = compare()
    assert "Pick: nudged" in output
    table = json.loads(Path("runs/comparison.json").read_text())
    assert table["pick"] == "nudged"
    assert table["luck"] == pytest.approx(0.2)
    leads = {name: row.get("lead") for name, row in table["versions"].items()}
    assert leads["shorter"] == pytest.approx(0.2)
    assert leads["nudged"] == pytest.approx(0.3)
    beat = {name for name, row in table["versions"].items() if row["beats_base"]}
    assert beat == {"nudged"}
    # Half the games is measured against the pick, and can't be picked.
    assert table["all_games_over_half"]["points"] == pytest.approx(0.3)
    assert table["all_games_over_half"]["beats"]
    assert "old-design" not in table["versions"]
    assert "old-design" in output


def test_uses_the_newest_run_and_shared_player_games(scored):
    only_here = {"game": "z", "player": 1, "first": 5, "all": 5}
    scored("base", 3, extra=[only_here])
    scored("other-start", 3)
    scored("nudged", 0, "2026-01-01-000000")
    scored("nudged", 6, "2026-01-02-000000")
    compare()
    table = json.loads(Path("runs/comparison.json").read_text())
    assert table["versions"]["nudged"]["lead"] == pytest.approx(0.3)
    assert table["versions"]["nudged"]["player_games"] == 30


def test_refuses_stale_unscored_or_missing_runs(scored):
    assert "whos-that-dot train" in compare(1)
    base = scored("base", 3)
    assert compare(1).endswith("Run whos-that-dot train --version other-start\n")
    scored("other-start", 3)
    nudged = scored("nudged", 6)
    (nudged / "score.json").unlink()
    assert compare(1).endswith("Run whos-that-dot score --version nudged\n")
    (base / "run.json").write_text(json.dumps({"version": "base", "loss": 1}))
    assert compare(1).endswith("Run whos-that-dot train\n")
