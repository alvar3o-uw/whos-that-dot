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


def call(command, status=0, version=None):
    named = ["--version", version] if version else []
    result = subprocess.run(
        ["whos-that-dot", command, *named], check=False, capture_output=True, text=True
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
            ("2026-04-02", None),
            ("2026-03-21", None, "0040000001"),
        ]
    )
    call("train")
    output = call("score")
    network = "3 player-games, chance 50.0%): network 66.7%, spots-only rival"
    assert output.count(network) == 2
    [run] = Path("runs").iterdir()
    assert run.name in output
    saved = json.loads((run / "score.json").read_text())
    for name in ("headline", "whole_list"):
        assert saved[name]["network"] == pytest.approx(2 / 3)
        assert saved[name]["player_games"] == 3
        assert saved[name]["players"] == 2


def test_headline_ignores_players_after_the_first(cleaned):
    shorter = wander(4)
    shorter[500:] = np.nan
    training = made_up_game({7: CALM, 9: wander(2.5), 3: shorter})
    # Here 9 moves like 3, who is third on the list.
    middle = made_up_game({9: wander(4, 1000), 3: wander(4, 500)})
    cleaned([("2026-03-20", training), ("2026-03-21", middle)])
    call("train")
    call("score")
    [run] = Path("runs").iterdir()
    saved = json.loads((run / "score.json").read_text())
    headline, whole = saved["headline"], saved["whole_list"]
    assert (headline["players"], headline["player_games"]) == (2, 1)
    assert (whole["players"], whole["player_games"]) == (3, 2)
    assert headline["network"] == 1
    assert whole["network"] == 0.5


def test_rival_headline_ignores_players_after_the_first(cleaned):
    shorter = CALM - [30, 0]
    shorter[500:] = np.nan
    training = made_up_game({7: CALM, 9: CALM - [15, 0], 3: shorter})
    # Here 9 stands where 3 did, but among the first two he is nearest himself.
    middle = made_up_game({9: CALM - [30, 0]})
    cleaned([("2026-03-20", training), ("2026-03-21", middle)])
    call("train")
    call("score")
    [run] = Path("runs").iterdir()
    saved = json.loads((run / "score.json").read_text())
    assert saved["headline"]["spots_only"] == 1
    assert saved["whole_list"]["spots_only"] == 0


def test_names_the_best_square_size(cleaned):
    settings = Path("settings.toml")
    text = settings.read_text()
    # One 100 ft square holds everybody, so it can only name the first player.
    settings.write_text(text.replace("[3, 5, 8]", "[100, 3]"))
    game = made_up_game({7: CALM, 9: CALM - [30, 0]})
    cleaned([("2026-03-20", game), ("2026-03-21", game)])
    call("train")
    output = call("score")
    assert output.count("spots-only rival 100.0%") == 2
    assert "3 ft squares" in output
    [run] = Path("runs").iterdir()
    saved = json.loads((run / "score.json").read_text())
    assert saved["square_feet"] == 3
    assert saved["headline_by_square_feet"] == {"100": 0.5, "3": 1}


def test_uses_only_the_first_ten_clips(cleaned):
    changes = wander(2, 1000, 1200)
    changes[TEN_CLIPS:] = wander(0, 1000, 1200)[TEN_CLIPS:]
    cleaned([TRAINING, ("2026-03-21", made_up_game({9: changes}, 1200))])
    call("train")
    assert "network 100.0%" in call("score")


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


def test_saves_each_guess(cleaned):
    shorter = wander(4)
    shorter[500:] = np.nan
    training = made_up_game({7: CALM, 9: wander(2.5), 3: shorter})
    # Here 9 moves like 3, who is third on the list and can't be a first guess.
    middle = made_up_game({9: wander(4, 1000), 3: wander(4, 500)})
    cleaned([("2026-03-20", training), ("2026-03-21", middle)])
    call("train")
    call("score")
    [run] = Path("runs").iterdir()
    guesses = json.loads((run / "score.json").read_text())["guesses"]
    assert sorted(guesses, key=lambda guess: guess["player"]) == [
        {"game": "0000000001", "player": 3, "first": None, "all": 3},
        {"game": "0000000001", "player": 9, "first": 9, "all": 3},
    ]


def test_scores_the_named_version(cleaned):
    # 460 usable moments hold ten 9-second clips and fifteen of 6 seconds, but
    # one player has 451 in two stretches: nine of 9 seconds, still fifteen of 6.
    split = wander(0, 1000)
    split[1 + 210 : 240] = np.nan
    split[240 + 241 :] = np.nan
    cleaned([TRAINING, ("2026-03-21", made_up_game({7: split, 9: CIRCLING}))])
    call("train", version="shorter")
    call("train")
    for version, player_games in (("shorter", 2), ("base", 1)):
        output = call("score", version=version)
        assert f"{version}, middle pile, 90 s" in output
        assert f"({player_games} player-games" in output
    message = "Run whos-that-dot train --version half\n"
    assert call("score", 1, "half").endswith(message)
    assert "nonsense" in call("score", 1, "nonsense")
