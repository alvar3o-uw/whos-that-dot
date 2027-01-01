"""score-season on made-up games: tiny networks, trained once for this file."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from conftest import cleaned_in, made_up_game, wander
from test_final import FINAL_SETTINGS

from whos_that_dot import final, runs, season_score, stamp

REPO = Path(__file__).parents[1]
SOURCE = Path("private/tracking_data")
CHECK = Path("runs/season-check.json")
REPORT = Path("runs/season-report.json")
CONTROLS = ("0022500901", "0022500902")
SEASON = {
    "0022600101": ("2026-10-21", 1),
    "0022600102": ("2026-11-05", 2),
    "0022600103": ("2026-12-01", 2),
}


def call(*args, status=0):
    result = subprocess.run(
        ["whos-that-dot", *args], check=False, capture_output=True, text=True
    )
    assert result.returncode == status, result.stdout + result.stderr
    if status:
        assert len(result.stderr.splitlines()) == 1
    return result.stdout + result.stderr


def pair(shift, swapped=False):
    """Two players in the same places: 9 walks 7's path backwards.

    Only the order of the moments tells them apart, so shuffling hides it.
    """
    path = wander(3, shift)
    return {7: path[::-1], 9: path} if swapped else {7: path, 9: path[::-1]}


def write_source(number, tracks, day=None, team_of_7=1):
    """Save one game as the private copy holds it: inches, a row per dot."""
    folder = SOURCE / number
    folder.mkdir(parents=True, exist_ok=True)
    start = 1_000_000
    clock = {"period": 1, "gameClockTime": "12:00", "gameClockRunning": True}
    event = {"event": "Time#show", "timestamp": start, "metadata": clock}
    (folder / "companion_events.json").write_text(json.dumps([event]))
    if day:
        box = {
            "gameId": number,
            "gameEt": day + "T19:00:00-04:00",
            "homeTeam": {"teamId": team_of_7, "players": [{"personId": 7}]},
            "awayTeam": {"teamId": 1, "players": [{"personId": 9}]},
        }
        (folder / "boxscore.json").write_text(json.dumps({"game": box}))
    rows = []
    for i in range(600):
        ts = start + 200 * i
        rows.append((number, ts, "ball", False, 240.0, 0.0, False))
        for player, track in tracks.items():
            x, y = (track[i] * 12).tolist()
            rows.append((number, ts, str(player), True, x, y, False))
    names = ("game_id", "ts", "entity", "on_court", "x", "y", "filled")
    columns = dict(zip(names, map(list, zip(*rows)), strict=True))
    pq.write_table(pa.table(columns), SOURCE / f"tracking_{number}.parquet")


def write_season(swapped=()):
    for i, (number, (day, team)) in enumerate(SEASON.items()):
        write_source(number, pair(400 + 50 * i, number in swapped), day, team)


def clean_season():
    call("clean-season", "--from", "private")


def always_guess_9(version):
    """Fix a network's answer, so no score depends on what this machine learns."""
    folder = runs.newest(version)
    place = json.loads((folder / "run.json").read_text())["players"].index(9)
    path, saved = folder / "weights.pt", folder / "stamp.json"
    weights = {name: value * 0 for name, value in torch.load(path).items()}
    weights["scores.1.bias"][place] = 1
    torch.save(weights, path)
    record = json.loads(saved.read_text())
    record["outputs"][str(path)] = stamp.fingerprint(path)
    saved.write_text(json.dumps(record))


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Version 1 in miniature: five tiny networks and their locked final report."""
    root = tmp_path_factory.mktemp("trained")
    with pytest.MonkeyPatch.context() as patch:
        save = cleaned_in(root, patch)
        settings = Path("settings.toml")
        text = settings.read_text().replace(
            "moments_per_second = 5",
            "moments_per_second = 5\nlongest_gap_seconds = 1.2",
        )
        settings.write_text(text.replace("steps = 60", "steps = 150") + FINAL_SETTINGS)
        shutil.copy(REPO / "season.toml", "season.toml")
        days = ["2026-01-19", "2026-01-20", "2026-01-21", "2026-03-21"]
        games = [(day, pair(60 * i)) for i, day in enumerate(days)]
        games += [
            ("2026-04-02", pair(300), CONTROLS[0]),
            ("2026-04-03", pair(350), CONTROLS[1]),
        ]
        save(
            [
                (day, made_up_game(tracks) | {"appeared": np.ones(2, bool)}, *number)
                for day, tracks, *number in games
            ]
        )
        clean = Path("data/clean")
        (clean / "players.json").write_text(
            json.dumps({"7": {"role": "PG"}, "9": {"role": "PG"}})
        )
        outputs = [path for path in clean.iterdir() if path.name != "stamp.json"]
        raw = Path("data/raw"), "download"
        stamp.write(clean, stamp.start("clean", [], raw), sorted(outputs))
        for name in ("1", "2", "3", "no-ball", "scrambled"):
            call("train", "--version", f"final-{name}")
        always_guess_9("final-scrambled")
        call("score", "--final")
        write_source(CONTROLS[0], pair(300))
        write_source(CONTROLS[1], pair(350))
        write_season()
        clean_season()
    return root


@pytest.fixture
def world(trained, tmp_path, monkeypatch):
    """A fresh copy for each test, so no test sees another's changes."""
    shutil.copytree(trained, tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)


def read(path):
    return json.loads(path.read_text())


def test_still_knows_them(world):
    call("score-season", "--check")
    check = read(CHECK)
    assert check["passed"] is True
    assert check["share_found"] == 1
    assert check["score"]["player_games"] == 4

    output = call("score-season")
    report = read(REPORT)
    main, lead = report["headline"]["main"], report["headline"]["lead"]
    assert report["still_knows"] is True
    assert "Verdict: it still knows how they move" in output
    # Three games with both players in each.
    assert main["player_games"] == lead["player_games"] == 6
    assert main["games"] == lead["games"] == 3
    assert len(main["starts"]) == 3
    assert main["mean"] == 1
    assert lead["points"] == pytest.approx(
        main["mean"] - report["headline"]["scrambled"]["accuracy"]
    )
    assert report["headline"]["scrambled"]["accuracy"] == 0.5
    assert lead["low"] > 0
    last = read(Path("runs/final-report.json"))["headline"]
    assert report["last_april"]["mean"] == last["mean"]
    assert report["drop"] == pytest.approx(last["mean"] - main["mean"])
    assert {"main", "scrambled", "spots_only", "lead"} <= set(report["whole_list"])

    # Player 7 changes teams after October; player 9 never does.
    teams, months = report["splits"]["team"], report["splits"]["month"]
    assert teams["same"]["player_games"] == 4
    assert teams["new"]["player_games"] == 2
    assert {month: part["player_games"] for month, part in months.items()} == {
        "2026-10": 2,
        "2026-11": 2,
        "2026-12": 2,
    }

    # Every guess is saved, so a separate recount is possible.
    guesses = report["guesses"]
    assert len(guesses) == 6
    assert all(g["first"]["main"] == [g["player"]] * 3 for g in guesses)
    assert {(g["game"], g["player"]) for g in guesses if g["new_team"]} == {
        ("0022600102", 7),
        ("0022600103", 7),
    }


def test_an_unproven_lead_is_a_no(world):
    """Two games right and one wrong: ahead, but not in the whole range."""
    write_season(swapped=["0022600103"])
    clean_season()
    call("score-season", "--check")
    output = call("score-season")
    report = read(REPORT)
    assert report["still_knows"] is False
    assert "still knows how they move" not in output
    assert "Verdict: it doesn't" in output
    assert report["headline"]["main"]["mean"] == pytest.approx(2 / 3)
    lead = report["headline"]["lead"]
    assert lead["low"] <= 0 < lead["points"]


def test_the_verdict_comes_from_the_first_players_only(world):
    """A list of one is always guessed right, so only the whole list has a lead."""
    version_1 = season_score._version_1() | {"first": 1}
    report = season_score._evaluate(version_1)
    assert report["whole_list"]["lead"]["low"] > 0
    assert report["headline"]["lead"]["points"] == 0
    assert report["still_knows"] is False


def test_refuses_without_a_check(world):
    assert "score-season --check" in call("score-season", status=1)
    assert not REPORT.exists()


def test_failed_check_keeps_the_season_closed(world):
    # The same players, guessed wrong: the score is off.
    for number, shift in zip(CONTROLS, (300, 350), strict=True):
        write_source(number, pair(shift, swapped=True))
    clean_season()
    assert "Check failed" in call("score-season", "--check", status=1)
    check = read(CHECK)
    assert check["passed"] is False
    assert check["share_found"] == 1
    assert "score-season --check" in call("score-season", status=1)
    assert not REPORT.exists()


def test_check_fails_when_player_games_are_missing(world):
    (SOURCE / f"tracking_{CONTROLS[1]}.parquet").unlink()
    clean_season()
    assert "Check failed" in call("score-season", "--check", status=1)
    check = read(CHECK)
    assert check["passed"] is False
    assert check["share_found"] == 0.5
    assert check["score"]["mean"] == check["expected"]


def change_code(path):
    """Stand in for an edited module: the saved record names other code."""
    saved = read(path)
    saved["inputs"]["code"]["season_score.py"] = "0" * 64
    path.write_text(json.dumps(saved))


def append(path, text=b"\n# changed\n"):
    path.write_bytes(path.read_bytes() + text)


CHANGES = {
    "season settings": lambda path: append(Path("season.toml")),
    "version 1 settings": lambda path: append(Path("settings.toml")),
    "a cleaned game": lambda path: append(Path("data/season-2026-27/0022600101.npz")),
    "code": change_code,
}


def test_a_saved_report_runs_no_network(world, monkeypatch, capsys):
    def no_network(*args, **kwargs):
        raise AssertionError("A network ran")

    call("score-season", "--check")
    with monkeypatch.context() as patch:
        patch.setattr(final, "_predict", no_network)
        with pytest.raises(AssertionError, match="A network ran"):
            season_score.run()
    call("score-season")
    monkeypatch.setattr(final, "_predict", no_network)
    season_score.run()
    assert "saved report" in capsys.readouterr().out


def test_scores_once_then_prints_the_saved_report(world):
    call("score-season", "--check")
    first = call("score-season")
    saved = REPORT.read_bytes()
    again = call("score-season")
    assert "saved report" in again
    assert first.splitlines()[-1] == again.splitlines()[-1]
    assert REPORT.read_bytes() == saved
    for change in CHANGES.values():
        before = {
            path: path.read_bytes()
            for path in (
                REPORT,
                Path("season.toml"),
                Path("settings.toml"),
                Path("data/season-2026-27/0022600101.npz"),
            )
        }
        change(REPORT)
        assert "hanged" in call("score-season", status=1)
        for path, content in before.items():
            path.write_bytes(content)
    assert "saved report" in call("score-season")


@pytest.mark.parametrize("name", ["season settings", "code"])
def test_an_old_check_does_not_count(world, name):
    call("score-season", "--check")
    CHANGES[name](CHECK)
    assert "score-season --check" in call("score-season", status=1)
    assert not REPORT.exists()
