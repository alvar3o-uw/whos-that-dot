import json
import subprocess
from pathlib import Path

import pytest
from conftest import made_up_game, wander

from whos_that_dot import compare as compare_code
from whos_that_dot import stamp

PLAYERS = [*range(10), 99]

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

    def save(version, right, time="2026-01-01-000000", extra=(), players=PLAYERS):
        run = Path(f"runs/{time}-{version}")
        run.mkdir(parents=True)
        record = {"version": version, "players": players}
        (run / "run.json").write_text(json.dumps(record))
        guesses = [
            {"game": game, "player": player, "first": named, "all": named}
            for game in ("a", "b", "c")
            for player in range(10)
            for named in [player if player < right else -1]
        ]
        # Player 99 isn't among the first players, so he never counts.
        guesses.append({"game": "a", "player": 99, "first": None, "all": 99})
        guesses += extra
        previous = Path("data/clean"), "clean"
        stamp.write(
            run, stamp.start("train", [], previous, version), [run / "run.json"]
        )
        scores = {"made_from": compare_code.made_from(run), "guesses": guesses}
        for name, key in (("headline", "first"), ("whole_list", "all")):
            rows = [guess for guess in guesses if guess[key] is not None]
            share = sum(guess[key] == guess["player"] for guess in rows) / len(rows)
            scores[name] = {"players": 10, "network": share, "spots_only": 0.1}
        (run / "score.json").write_text(json.dumps(scores))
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


def test_shows_the_pair_that_decided(scored):
    scored("base", 3)
    scored("other-start", 4)
    scored("shorter", 6)
    # One of ten over the pick only ties the luck.
    scored("nudged", 7)
    output = compare()
    assert "Pick: shorter" in output
    assert "nudged over shorter: +10.0% (+10.0% to +10.0%)" in output
    table = json.loads(Path("runs/comparison.json").read_text())
    last = table["steps"][-1]
    assert (last["name"], last["against"], last["beats"]) == (
        "nudged",
        "shorter",
        False,
    )
    assert last["gap"]["player_games"] == 30


def test_refuses_scores_that_do_not_belong_to_the_run(scored):
    base, other = scored("base", 3), scored("other-start", 4)
    kept = (base / "score.json").read_text()
    (base / "score.json").write_text((other / "score.json").read_text())
    assert compare(1).endswith("Run whos-that-dot score\n")
    # Guesses that no longer add up to the saved score.
    (base / "score.json").write_text(kept.replace('"first": 1,', '"first": 5,'))
    assert compare(1).endswith("Run whos-that-dot score\n")
    (base / "score.json").write_text(kept)
    compare()


def test_refuses_versions_with_another_player_list(scored):
    scored("base", 3)
    scored("other-start", 4)
    scored("nudged", 6, players=[*range(9), 99, 9])
    assert "nudged has another player list" in compare(1)


def test_ignores_a_run_that_stopped_while_saving(scored):
    scored("base", 3)
    scored("other-start", 4)
    unfinished = Path("runs/2027-01-01-000000")
    unfinished.mkdir()
    (unfinished / "run.json").write_text('{"version": "ba')
    compare()


def test_refuses_stale_unscored_or_missing_runs(scored):
    assert "whos-that-dot train" in compare(1)
    base = scored("base", 3)
    assert compare(1).endswith("Run whos-that-dot train --version other-start\n")
    scored("other-start", 3)
    nudged = scored("nudged", 6)
    (nudged / "score.json").unlink()
    assert compare(1).endswith("Run whos-that-dot score --version nudged\n")
    (base / "run.json").write_text(json.dumps({"version": "base", "players": []}))
    assert compare(1).endswith("Run whos-that-dot train\n")
