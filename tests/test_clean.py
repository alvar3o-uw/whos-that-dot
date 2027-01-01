import gzip
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from whos_that_dot import download, stamp

ZIP = Path("data/raw/archive.zip")
CLEAN = Path("data/clean")
SETTINGS = Path("settings.toml")
FIRST = "0020000001"
LAST = "0020000009"
ROOT = "NBA-2025-26-all-Tracking/games"


def row(ms, x, period=1):
    return {
        "phase": "period",
        "period": period,
        "timestamp_ms": ms,
        "game_clock_ms": 10000 - ms,
        "home_players": [
            {"player_id": 7, "team_id": 10, "xyz": [x, -2, 6], "on_court": True},
            {"player_id": 8, "team_id": 10, "xyz": [1, 2, 3], "on_court": False},
        ],
        "away_players": [
            {"player_id": 9, "team_id": 20, "xyz": [4, 5, 6], "on_court": True}
        ],
        "ball": {"xyz": [2, x, 8]},
    }


def game(archive, day, number, rows=None):
    lines = [
        json.dumps(dict(r, game_id=number)) for r in rows or [row(0, 1), row(200, 2)]
    ]
    archive.writestr(
        f"{ROOT}/{day}/{number}/tracking.jsonl.gz",
        gzip.compress("\n".join(lines).encode()),
    )


@pytest.fixture
def archive(tmp_path, monkeypatch):
    config = SETTINGS.read_text()
    monkeypatch.chdir(tmp_path)
    SETTINGS.write_text(config)
    ZIP.parent.mkdir(parents=True)
    with ZipFile(ZIP, "w") as file:
        game(file, "2026-04-01", LAST)
        yield file


def clean(file, status=0, stale=False):
    file.close()
    snapshot = stamp.start("download", [Path(download.__file__), Path(stamp.__file__)])
    stamp.write(ZIP.parent, snapshot, [ZIP])
    if stale:
        ZIP.write_bytes(b"changed")
    result = subprocess.run(
        ["whos-that-dot", "clean"], check=False, capture_output=True, text=True
    )
    assert result.returncode == status, result.stderr
    if status:
        assert len(result.stderr.splitlines()) == 1
    return result.stdout + result.stderr


def test_whole_game(archive):
    missing = dict(
        row(1400, None),
        away_players=[],
        ball={"xyz": [float("inf"), 2, 0]},
        game_clock_ms=None,
    )
    game(
        archive,
        "2026-01-19",
        FIRST,
        [
            row(1000, 0),
            row(1190, 99),
            row(1200, 1),
            missing,
            row(2400, 7),
            row(3800, 14),
            dict(row(4000, 20), phase="interval"),
            row(5000, 25, 2),
            row(5200, 26, 2),
        ],
    )
    clean(archive)
    nan = np.nan
    with np.load(CLEAN / f"{FIRST}.npz", allow_pickle=False) as data:
        assert data["game_id"].item() == FIRST
        assert data["date"].item() == "2026-01-19"
        np.testing.assert_equal(data["period"], [1] * 15 + [2, 2])
        np.testing.assert_allclose(
            data["clock"],
            [9, 8.8, 8.6, 8.4, 8.2, 8, 7.8, 7.6] + [nan] * 6 + [6.2, 5, 4.8],
        )
        x = [0, 1, 2, 3, 4, 5, 6, 7] + [nan] * 6 + [14, 25, 26]
        seen = [True, True] + [False] * 5 + [True] + [False] * 6 + [True] * 3
        np.testing.assert_equal(
            data["ball"], [[2, v] if np.isfinite(v) else [nan, nan] for v in x]
        )
        np.testing.assert_equal(data["ball_seen"], seen)
        assert set(data["player_ids"]) == {7, 9}
        home, away = [list(data["player_ids"]).index(i) for i in (7, 9)]
        assert data["team_ids"][home] == 10
        assert data["team_ids"][away] == 20
        np.testing.assert_equal(
            data["players"][home],
            [[v, -2] if np.isfinite(v) else [nan, nan] for v in x],
        )
        np.testing.assert_equal(data["players_seen"][home], seen)
        np.testing.assert_equal(data["players"][away, 2], [4, 5])
        assert not data["players_seen"][away, 2]
        for key in ("clock", "ball", "players"):
            assert data[key].dtype == np.float32


def test_choice_and_cleanup(archive):
    for number in ("0020000004", "0020000003", "0020000002", FIRST):
        game(archive, "2026-03-20", number)
    game(archive, "2026-01-19", "0020000005")
    game(archive, "2026-02-30", "0020000006")
    game(archive, "2026-02-01", "0010000007")
    game(archive, "2026-03-21", "0020000008")
    game(archive, "2026-04-02", "0020000010")
    archive.writestr("../escaped", b"bad")
    CLEAN.mkdir(parents=True)
    (CLEAN / "old.npz").touch()
    (CLEAN / "keep").touch()
    output = clean(archive).lower()
    assert "middle: 2 saved of 2" in output
    assert "training: 5 saved of 5" in output
    assert {p.stem for p in CLEAN.glob("*.npz")} == {
        FIRST,
        "0020000003",
        "0020000010",
        "0020000005",
        "0020000002",
        "0020000004",
        "0020000008",
        LAST,
    }
    assert (CLEAN / "keep").exists()
    assert not Path("escaped").exists()
    stamp.check(CLEAN, "clean")


def test_players(archive):
    def roster(day, number, position):
        players = {
            "7": {"name": "Sam", "position": position},
            "8": {"name": "Alex", "position": None},
            "9": {"position": "SF"},
        }
        archive.writestr(
            f"{ROOT}/{day}/{number}/metadata.json", json.dumps({"players": players})
        )

    game(archive, "2026-01-19", FIRST)
    roster("2026-01-19", FIRST, "SG")
    roster("2026-04-01", LAST, "PG")
    game(archive, "2026-03-21", "0020000002")
    for day, number, rows in [
        ("2026-02-01", "0020000003", [row(0, 1)]),
        ("2026-04-12", "0020000004", None),
        ("2026-04-13", "0020000005", None),
        ("2026-04-15", "0040000006", None),
    ]:
        game(archive, day, number, rows)
        roster(day, number, "C")

    clean(archive)
    path = CLEAN / "players.json"
    assert path.is_file()
    assert json.loads(path.read_text()) == {
        "7": {"name": "Sam", "roles": {"SG": 1, "PG": 1}, "role": "PG"},
        "8": {"name": "Alex", "roles": {}, "role": None},
        "9": {"name": "", "roles": {"SF": 2}, "role": "SF"},
    }


def test_players_stamp(archive):
    game(archive, "2026-01-19", FIRST)
    clean(archive)
    assert str(CLEAN / "players.json") in stamp.check(CLEAN, "clean").outputs


def test_unusable(archive):
    game(archive, "2026-01-19", FIRST)
    archive.writestr(f"{ROOT}/2026-02-01/0020000002/tracking.jsonl.gz", b"bad")
    game(archive, "2026-02-02", "0020000003")
    archive.writestr(
        f"{ROOT}/2026-03-20/0020000004/tracking.jsonl.gz", bytes(50_000_001)
    )
    output = clean(archive)
    assert "0020000002" in output and "0020000004" in output
    assert {p.stem for p in CLEAN.glob("*.npz")} == {FIRST, LAST, "0020000003"}


def test_empty_range(archive):
    game(archive, "2026-01-19", FIRST, [row(0, 1), row(10800001, 2)])
    output = clean(archive, 1)
    assert FIRST in output and "training" in output.lower()
    assert not (CLEAN / "stamp.json").exists()


def test_stale_zip(archive):
    assert "whos-that-dot download" in clean(archive, 1, stale=True)


def test_clean_stamp(archive):
    game(archive, "2026-01-19", FIRST)
    clean(archive)
    before = SETTINGS.read_text()
    after = before.replace("steps = 6000", "steps = 10")
    assert after != before
    SETTINGS.write_text(after)
    stamp.check(CLEAN, "clean")
    original = SETTINGS.read_text()
    SETTINGS.write_text(
        original.replace("longest_gap_seconds = 1.2", "longest_gap_seconds = 1.0")
    )
    with pytest.raises(stamp.Stale, match="whos-that-dot clean"):
        stamp.check(CLEAN, "clean")
    SETTINGS.write_text(original)
    (CLEAN / f"{FIRST}.npz").unlink()
    with pytest.raises(stamp.Stale, match="whos-that-dot clean"):
        stamp.check(CLEAN, "clean")
    ZIP.write_bytes(b"changed")
    with pytest.raises(stamp.Stale, match="whos-that-dot download"):
        stamp.check(CLEAN, "clean")


@pytest.mark.parametrize("change", ["code", "parent", "input"])
def test_change_during_clean(archive, monkeypatch, change):
    from whos_that_dot import clean as cleaner

    game(archive, "2026-01-19", FIRST)
    archive.close()
    stamp.write(ZIP.parent, stamp.start("download", []), [ZIP])
    code = Path("clean.py")
    code.write_text("original")
    monkeypatch.setattr(cleaner, "__file__", str(code))
    choose = cleaner.choose

    def edit(config):
        yield from choose(config)
        path = {"code": code, "parent": ZIP.parent / "stamp.json", "input": ZIP}[change]
        with path.open("ab") as file:
            file.write(b" ")

    monkeypatch.setattr(cleaner, "choose", edit)
    with pytest.raises(stamp.Stale, match="Run whos-that-dot clean$"):
        cleaner.run()
    assert not (CLEAN / "stamp.json").exists()


@pytest.mark.parametrize(
    "first,last,error",
    [
        ("2026-01-19", "2026-03-21", "overlap"),
        ("2026-04-01", "2026-04-02", "overlap"),
        ("2026-01-19", "2026-03-20", "duplicate"),
    ],
)
def test_shared_games(archive, first, last, error):
    config = SETTINGS.read_text().replace(
        "training_first = 2026-01-19", f"training_first = {first}"
    )
    SETTINGS.write_text(
        config.replace("training_last = 2026-03-20", f"training_last = {last}")
    )
    game(archive, first, LAST if error == "duplicate" else FIRST)
    CLEAN.mkdir()
    for name in ("stamp.json", "old.npz"):
        (CLEAN / name).write_bytes(b"old")
    assert error in clean(archive, 1).lower()
    assert {p.name: p.read_bytes() for p in CLEAN.iterdir()} == {
        "stamp.json": b"old",
        "old.npz": b"old",
    }


def test_report(archive):
    game(
        archive,
        "2026-01-19",
        FIRST,
        [row(0, 1), row(200, 2), dict(row(400, 3), game_clock_ms=9800), row(600, 4, 2)],
    )
    game(
        archive,
        "2026-04-12",
        "0020000010",
        [row(t, 1, p) for p in range(1, 5) for t in (0, 200)],
    )
    game(archive, "2026-01-19", "0040000001")
    game(
        archive,
        "2026-04-15",
        "0050000001",
        [row(0, 1), dict(row(13380000, 1), game_clock_ms=10000)],
    )
    game(archive, "2026-04-13", "0020000011")
    output = clean(archive)
    assert "playoffs: 1 saved of 2, 1 short" in output
    assert "0050000001" in output and "clock never moves" in output
    assert "0020000011" in output
    report = CLEAN / "report.json"
    assert str(report) in stamp.check(CLEAN, "clean").outputs
    data = json.loads(report.read_text())
    assert data["training"] == {
        "saved": [FIRST],
        "short": [FIRST],
        "repaired": {},
        "refused": {},
    }
    assert data["middle"]["saved"] == [LAST]
    assert data["last"]["saved"] == ["0020000010"]
    assert data["last"]["short"] == []
    assert data["playoffs"]["saved"] == ["0040000001"]
    assert "clock never moves" in data["playoffs"]["refused"]["0050000001"]
    assert data["left_out"] == ["0020000011"]
    with np.load(CLEAN / f"{FIRST}.npz") as saved:
        np.testing.assert_equal(saved["clock"], [10, np.float32(9.8)])


def test_repairs(archive):
    rows = [
        row(0, 1),
        dict(row(200, 2), game_clock_ms=None),
        row(400, 3),
        dict(row(600400, 4), game_clock_ms=9600),
        dict(row(14000000, 5), game_clock_ms=9600),
    ]
    for moment in rows:
        for side in ("home_players", "away_players"):
            moment[side][0]["team_id"] = None
    game(archive, "2026-01-19", FIRST, rows)
    archive.writestr(
        f"{ROOT}/2026-01-19/{FIRST}/metadata.json",
        json.dumps({"game": {"homeTeam": {"teamId": 41}, "awayTeam": {"teamId": 52}}}),
    )
    output = clean(archive)
    repairs = json.loads((CLEAN / "report.json").read_text())["training"]["repaired"][
        FIRST
    ]
    assert len(repairs) == 2
    team, trim = repairs
    assert "team" in team and team in output
    assert "trimmed period" in trim and trim not in output
    assert "1 trimmed period" in output and "data/clean/report.json" in output
    assert FIRST in output
    with np.load(CLEAN / f"{FIRST}.npz") as saved:
        assert dict(zip(saved["player_ids"], saved["team_ids"])) == {7: 41, 9: 52}
        np.testing.assert_equal(saved["players"][0, :, 0], [1, 2, 3])


@pytest.mark.parametrize(
    "metadata", [None, b" " * 1000001, b"{", b'{"game":{"homeTeam":{"teamId":1.5}}}']
)
def test_bad_metadata(archive, metadata):
    game(archive, "2026-01-19", FIRST)
    moment = row(0, 1)
    moment["home_players"][0]["team_id"] = None
    game(archive, "2026-04-02", "0020000010", [moment, row(200, 2)])
    if metadata is not None:
        archive.writestr(f"{ROOT}/2026-04-02/0020000010/metadata.json", metadata)
    output = clean(archive)
    assert "metadata.json" in output and "0020000010" in output
    assert not (CLEAN / "0020000010.npz").exists()


@pytest.mark.parametrize(
    "key,value,error",
    [("last_first", "2026-04-01", "overlap"), ("middle_last", "2026-03-20", "Invalid")],
)
def test_invalid_dates(archive, key, value, error):
    import re

    SETTINGS.write_text(
        re.sub(rf"{key} = .*", f"{key} = {value}", SETTINGS.read_text())
    )
    game(archive, "2026-01-19", FIRST)
    assert error.lower() in clean(archive, 1).lower()
    assert not CLEAN.exists()
