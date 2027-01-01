import json
import subprocess
from pathlib import Path

from conftest import made_up_game, wander

CALM, CIRCLING, FAST = wander(0), wander(2), wander(3.5)

FINAL_SETTINGS = """
[versions.final-2]
piles = ["training", "middle"]
random_start = 2
[versions.final-3]
piles = ["training", "middle"]
random_start = 3
[versions.rehearse-1]
piles = ["training"]
random_start = 1
[versions.rehearse-2]
piles = ["training"]
random_start = 2
[versions.rehearse-3]
piles = ["training"]
random_start = 3
[versions.rehearse-no-ball]
piles = ["training"]
random_start = 1
use_ball = false
[versions.rehearse-scrambled]
piles = ["training"]
random_start = 1
scramble = true
[final]
versions = ["final-1", "final-2", "final-3"]
no_ball = "final-no-ball"
scrambled = "final-scrambled"
gif_version = "final-1"
square_feet = 3
[rehearse]
versions = ["rehearse-1", "rehearse-2", "rehearse-3"]
no_ball = "rehearse-no-ball"
scrambled = "rehearse-scrambled"
gif_version = "rehearse-1"
square_feet = 3
"""


def call(*args, status=0):
    result = subprocess.run(
        ["whos-that-dot", *args], check=False, capture_output=True, text=True
    )
    assert result.returncode == status, result.stderr
    if status:
        assert len(result.stderr.splitlines()) == 1
    return result.stdout + result.stderr


def setup_world(cleaned, *, include_locked=True):
    settings = Path("settings.toml")
    settings.write_text(settings.read_text() + FINAL_SETTINGS)
    games = [
        ("2026-01-19", made_up_game({7: CALM, 9: CIRCLING, 5: FAST})),
        ("2026-01-20", made_up_game({5: wander(3.5, 50), 7: wander(0, 50)})),
        (
            "2026-03-21",
            made_up_game({7: wander(0, 100), 9: wander(2, 100), 5: wander(3.5, 100)}),
        ),
    ]
    if include_locked:
        games += [
            (
                "2026-04-02",
                made_up_game(
                    {7: wander(0, 200), 9: wander(2, 200), 5: wander(3.5, 200)}
                ),
            ),
            (
                "2026-04-15",
                made_up_game({7: wander(0, 300), 9: wander(2, 300)}),
                "0040000001",
            ),
        ]
    else:
        games += [
            ("2026-04-02", None),
            ("2026-04-15", None, "0040000001"),
        ]
    cleaned(games, old=["0000000001"])
    # Add players.json and traded.json player metadata, then re-stamp clean.
    from whos_that_dot import stamp

    clean_dir = Path("data/clean")
    (clean_dir / "traded.json").write_text(
        json.dumps(
            {
                "players": {
                    "5": {"old_team": 1, "new_team": 2, "old_games": ["0000000001"]}
                },
                "games": ["0000000001"],
            }
        )
    )
    (clean_dir / "players.json").write_text(
        json.dumps(
            {
                "7": {"name": "Seven", "roles": {"PG": 2}, "role": "PG"},
                "9": {"name": "Nine", "roles": {"PG": 2}, "role": "PG"},
                "5": {"name": "Five", "roles": {"C": 2}, "role": "C"},
            }
        )
    )
    outputs = sorted(
        p for p in clean_dir.iterdir() if p.name != "stamp.json" and p.is_file()
    )
    stamp.write(
        clean_dir, stamp.start("clean", [], (Path("data/raw"), "download")), outputs
    )


def test_rehearse_runs_all_five_tests_without_opening_locked_piles(cleaned):
    setup_world(cleaned, include_locked=False)
    for version in (
        "rehearse-1",
        "rehearse-2",
        "rehearse-3",
        "rehearse-no-ball",
        "rehearse-scrambled",
    ):
        call("train", "--version", version)

    output = call("score", "--rehearse")
    assert "Rehearsal" in output
    report_path = Path("runs/rehearsal-report.json")
    assert report_path.is_file()
    assert not Path("runs/final-freeze.json").exists()
    report = json.loads(report_path.read_text())
    assert report["pile"] == "middle"
    assert set(report["tests"]) >= {
        "scrambled",
        "changed_teams",
        "same_role",
        "no_ball",
    }
    assert len(report["headline"]["starts"]) == 3


def test_final_freezes_once_repeats_and_refuses_tampering(cleaned):
    setup_world(cleaned, include_locked=True)
    for version in (
        "final-1",
        "final-2",
        "final-3",
        "final-no-ball",
        "final-scrambled",
    ):
        call("train", "--version", version)

    first_out = call("score", "--final")
    freeze_path = Path("runs/final-freeze.json")
    report_path = Path("runs/final-report.json")
    assert freeze_path.is_file()
    assert report_path.is_file()
    freeze = json.loads(freeze_path.read_text())
    report = json.loads(report_path.read_text())
    assert freeze["final_config"]["gif_version"] == "final-1"
    assert report["pile"] == "last"
    assert report["playoffs"] is not None
    assert "PG" in report["tests"]["same_role"]["by_role"]
    assert report["tests"]["changed_teams"]["traded_players_in_old"] == 1
    assert "Final" in first_out


def test_final_repeat_and_tamper_guards(cleaned):
    setup_world(cleaned, include_locked=True)
    for version in (
        "final-1",
        "final-2",
        "final-3",
        "final-no-ball",
        "final-scrambled",
    ):
        call("train", "--version", version)

    call("score", "--final")
    freeze_path = Path("runs/final-freeze.json")
    report_path = Path("runs/final-report.json")
    before_bytes = report_path.read_bytes()

    # Repeat call with unchanged inputs returns saved report identically.
    repeat_out = call("score", "--final")
    assert "saved report" in repeat_out.lower()
    assert report_path.read_bytes() == before_bytes

    # Partial freeze (freeze exists without report) is refused.
    report_path.unlink()
    err = call("score", "--final", status=1)
    assert "partial" in err.lower() or "without" in err.lower()

    # Restore report, then mutate settings.toml -> refused.
    report_path.write_bytes(before_bytes)
    settings = Path("settings.toml")
    settings.write_text(settings.read_text() + "\n# mutated after freeze\n")
    err = call("score", "--final", status=1)
    assert "frozen" in err.lower() or "changed" in err.lower()
    assert freeze_path.is_file()

    # Orphaned final-report.json without final-freeze.json -> refused.
    freeze_path.unlink()
    err = call("score", "--final", status=1)
    assert "orphan" in err.lower() or "without" in err.lower()


def test_final_refuses_in_sample_score_and_duplicate_versions(cleaned):
    setup_world(cleaned, include_locked=True)
    call("train", "--version", "final-1")
    err = call("score", "--version", "final-1", status=1)
    assert "middle" in err.lower()

    # Duplicate versions in [final] are refused before freeze.
    settings = Path("settings.toml")
    settings.write_text(
        settings.read_text().replace(
            'versions = ["final-1", "final-2", "final-3"]',
            'versions = ["final-1", "final-1", "final-1"]',
        )
    )
    for version in ("final-no-ball", "final-scrambled"):
        call("train", "--version", version)
    err = call("score", "--final", status=1)
    assert "distinct" in err.lower()
    assert not Path("runs/final-freeze.json").exists()
