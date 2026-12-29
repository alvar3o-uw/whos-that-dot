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
    lines = [json.dumps(dict(r, game_id=number)) for r in rows or [row(0, 1)]]
    archive.writestr(
        f"{ROOT}/{day}/{number}/tracking.jsonl.gz",
        gzip.compress("\n".join(lines).encode()),
    )


@pytest.fixture
def archive(tmp_path, monkeypatch):
    config = SETTINGS.read_text().replace("training_games = 60", "training_games = 3")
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
        ],
    )
    clean(archive)
    nan = np.nan
    with np.load(CLEAN / f"{FIRST}.npz", allow_pickle=False) as data:
        assert data["game_id"].item() == FIRST
        assert data["date"].item() == "2026-01-19"
        np.testing.assert_equal(data["period"], [1] * 15 + [2])
        np.testing.assert_allclose(
            data["clock"], [9, 8.8, 8.6, 8.4, 8.2, 8, 7.8, 7.6] + [nan] * 6 + [6.2, 5]
        )
        x = [0, 1, 2, 3, 4, 5, 6, 7] + [nan] * 6 + [14, 25]
        seen = [True, True] + [False] * 5 + [True] + [False] * 6 + [True, True]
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
    assert "middle" in output and "2" in output and "20" in output
    assert {p.stem for p in CLEAN.glob("*.npz")} == {
        "0020000005",
        "0020000002",
        "0020000004",
        "0020000008",
        LAST,
    }
    assert (CLEAN / "keep").exists()
    assert not Path("escaped").exists()
    stamp.check(CLEAN, "clean")


def test_unusable(archive):
    game(archive, "2026-01-19", FIRST)
    archive.writestr(f"{ROOT}/2026-02-01/0020000002/tracking.jsonl.gz", b"bad")
    game(archive, "2026-02-02", "0020000003")
    archive.writestr(
        f"{ROOT}/2026-03-20/0020000004/tracking.jsonl.gz", bytes(50_000_001)
    )
    output = clean(archive)
    assert "0020000002" in output and "0020000004" in output
    assert {p.stem for p in CLEAN.glob("*.npz")} == {FIRST, LAST}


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
    after = before.replace("steps = 8000", "steps = 10")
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
