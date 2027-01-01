import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

GAME = "0022600001"
CONTROL = "0022500001"
SOURCE = Path("private/tracking_data")
SEASON = Path("data/season-2026-27")
CHECK = Path("data/season-check")


def event(ts=1000, period=1, clock="3:00", running=True):
    return {
        "event": "Time#show",
        "timestamp": ts,
        "metadata": {
            "period": period,
            "gameClockTime": clock,
            "gameClockRunning": running,
        },
    }


def game(number=GAME, day="2026-12-30", events=None, extra=()):
    folder = SOURCE / number
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "companion_events.json").write_text(
        json.dumps([event()] if events is None else events)
    )
    if number != CONTROL:
        box = {
            "gameId": number,
            "gameEt": day + "T23:00:00-04:00",
            "homeTeam": {"teamId": 8, "players": [{"personId": 1}, {"personId": 3}]},
            "awayTeam": {"teamId": 7, "players": [{"personId": 2}]},
        }
        (folder / "boxscore.json").write_text(json.dumps({"game": box}))
    rows = [
        (1000, "1", True, 24.0, -36.0, False),
        (1000, "ball", False, 12.0, 48.0, False),
        (1200, "2", True, 60.0, 0.0, False),
        *extra,
    ]
    table = pa.table(
        dict(
            game_id=[number] * len(rows),
            **dict(zip(("ts", "entity", "on_court", "x", "y", "filled"), zip(*rows))),
        )
    )
    path = SOURCE / f"tracking_{number}.parquet"
    pq.write_table(table, path)
    return path


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    root = Path.cwd()
    monkeypatch.chdir(tmp_path)
    for name in ("settings.toml", "season.toml"):
        Path(name).write_bytes(
            (root / name).read_bytes() if (root / name).exists() else b""
        )
    Path("data/clean").mkdir(parents=True)
    Path("data/clean/report.json").write_text(
        json.dumps({"last": {"saved": [CONTROL]}})
    )
    np.savez(
        "data/clean/" + CONTROL + ".npz",
        date="2026-04-10",
        player_ids=[1, 2],
        team_ids=[3, 4],
    )
    game(CONTROL)
    game()


def run():
    subprocess.run(
        ["whos-that-dot", "clean-season", "--from", str(SOURCE.parent.resolve())],
        check=True,
    )
    return json.loads((SEASON / "report.json").read_text())


def snapshot(folder):
    return {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_games_and_controls():
    game("0022600002", "2026-12-31")
    game("0022500002")
    original = snapshot(SOURCE.parent) | snapshot(Path("data/clean"))
    report = run()
    assert report["saved"] == report["short"] == [GAME]
    assert report["left_out"] == ["0022600002"]
    assert report["settings"]["season"]["last_day"] == "2026-12-30"
    assert report["settings"]["clean"]["moments_per_second"] == 5
    for folder, number, day, teams in [
        (SEASON, GAME, "2026-12-30", [8, 7]),
        (CHECK, CONTROL, "2026-04-10", [3, 4]),
    ]:
        path = folder / f"{number}.npz"
        info = json.loads((folder / "report.json").read_text())
        assert info["saved"] == [number]
        assert info["outputs"] == {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
        }
        assert "season.py" in str(info["code"]) and "clean.py" in str(info["code"])
        assert str(SOURCE.resolve().parent) not in json.dumps(info)
        with np.load(path) as data:
            assert data["game_id"] == number and data["date"] == day
            assert data["player_ids"].tolist() == [1, 2]
            assert data["team_ids"].tolist() == teams
            assert data["ball"][0].tolist() == [1, 4]
            assert data["players"][0, 0].tolist() == [2, -3]
            assert data["appeared"].tolist() == [False, True]
            np.testing.assert_allclose(data["clock"], [180, 179.8])
    first = snapshot(Path("data"))
    run()
    assert snapshot(Path("data")) == first
    assert snapshot(SOURCE.parent) | snapshot(Path("data/clean")) == original
    assert not Path("runs").exists()


@pytest.mark.parametrize(
    "problem,reason",
    [("clock", "clock"), ("cut", "parquet"), ("wrong", "game"), ("rows", "rows")],
)
def test_refuses_one(problem, reason):
    bad = "0022600003"
    path = game(bad)
    run()
    if problem == "clock":
        game(bad, events=[])
    elif problem == "cut":
        path.write_bytes(path.read_bytes()[:-8])
    elif problem == "wrong":
        path.write_bytes(game().read_bytes())
    else:
        pq.write_table(pa.table({"game_id": pa.repeat(bad, 1000001)}), path)
    report = run()
    assert report["saved"] == [GAME]
    assert reason in report["refused"][bad].lower()
    assert not (SEASON / f"{bad}.npz").exists()


def test_lineups_and_clock():
    game(
        events=[
            event(800, 100),
            event(1000, 1, "42.5", False),
            event(1200, 1, "42.5"),
            event(1300, 1, "bad"),
            event(1600, 2, "2:00", False),
            event(1800, 100),
        ],
        extra=[
            (ts, "1", True, 36.0, 12.0, False)
            for ts in (600, 800, 1400, 1600, 1800, 2000)
        ]
        + [
            (1200, "1", True, 900.0, 900.0, True),
            (1200, "3", False, 0.0, 0.0, False),
            (1200, "99", True, 0.0, 0.0, False),
        ],
    )
    report = run()
    assert "99" in str(report["repaired"][GAME])
    with np.load(SEASON / f"{GAME}.npz") as data:
        assert data["player_ids"].tolist() == [1, 2]
        assert data["period"].tolist() == [1, 1, 1]
        np.testing.assert_allclose(data["clock"], [42.5, 42.5, 42.3])
        assert data["players_seen"][0].tolist() == [True, False, True]
        assert data["players"][0, 1].tolist() == [2.5, -1]


def test_stray_frame():
    game(
        extra=[
            (ts, str(player), True, x, 0.0, False)
            for ts, x in [(1000, 24.0), (1200, 240.0), (1320, 24.0)]
            for player in (1, 2, 3)
        ]
    )
    report = run()
    assert "dropped 1 out-of-place frame" in report["repaired"][GAME]
    with np.load(SEASON / f"{GAME}.npz") as data:
        assert data["players_seen"].tolist() == [[True, False, True]] * 3
        assert data["players"][:, 1, 0].tolist() == [2] * 3
