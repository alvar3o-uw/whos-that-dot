import json
from pathlib import Path

import numpy as np
import pytest
from conftest import made_up_game, wander
from PIL import Image

from whos_that_dot import final, gif, stamp, train


def _ten_player_game(player_ids, moments=600, drop_player=None):
    """Build a synthetic game with 10 players on court and a moving ball."""
    tracks = {
        pid: wander(2.0 + 0.3 * i, shift=i * 7, moments=moments)
        for i, pid in enumerate(player_ids)
    }
    game = made_up_game(tracks, moments=moments)
    t = np.arange(moments, dtype=np.float32)
    game["ball"] = np.stack(
        [15.0 + 10.0 * np.sin(t / 25.0), 8.0 * np.cos(t / 30.0)], axis=1
    ).astype(np.float32)
    if drop_player is not None:
        idx = player_ids.index(drop_player)
        game["players_seen"][idx, :] = False
    return game


def test_select_play_is_deterministic_and_outcome_blind():
    # Two last-pile games; game B is earlier by date so it must be picked first.
    ids_early = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    ids_late = [100, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    listed = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    players_meta = {str(p): {"name": f"Player {p}", "role": "PG"} for p in listed}

    games = [
        ("0022500999", "2026-04-05", _ten_player_game(ids_late, moments=200)),
        ("0022500900", "2026-04-02", _ten_player_game(ids_early, moments=200)),
    ]
    play = gif.select_play(
        games,
        listed=listed,
        headline_count=5,
        rate=5,
        clip_seconds=9,
        players_meta=players_meta,
    )
    assert play["game_id"] == "0022500900"
    assert play["date"] == "2026-04-02"
    # Player 101 is highest-ranked top-100 player present in the earlier game.
    assert play["player_id"] == 101
    assert play["player_name"] == "Player 101"
    assert play["target_xy"].shape == (45, 2)
    assert play["others_xy"].shape == (9, 45, 2)
    assert play["ball_xy"].shape == (45, 2)
    assert play["start"] == 0

    play_second = gif.select_play(
        games,
        listed=listed,
        headline_count=5,
        rate=5,
        clip_seconds=9,
        players_meta=players_meta,
        game_index=1,
    )
    assert play_second["game_id"] == "0022500999"
    assert play_second["player_id"] == 100


def test_select_play_accepts_exact_45_sample_window_and_refuses_ineligible_first_game():
    ids = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    players_meta = {str(p): {"name": f"Player {p}", "role": "PG"} for p in ids}

    # Exact 45 samples starting at index 0 must succeed (checks 44 transitions).
    exact = _ten_player_game(ids, moments=45)
    play = gif.select_play(
        [
            ("0022500902", "2026-04-02", exact),
            ("0022500901", "2026-04-02", exact),
        ],
        listed=ids,
        headline_count=5,
        rate=5,
        clip_seconds=9,
        players_meta=players_meta,
    )
    assert play["game_id"] == "0022500901"
    assert play["start"] == 0

    # If the first game by (date, game_id) has no valid clip, refuse instead of silently switching.
    bad_first = _ten_player_game(ids, moments=100)
    bad_first["ball_seen"][:] = False
    good_second = _ten_player_game(ids, moments=100)
    with pytest.raises(ValueError, match="First last-pile game 0022500900"):
        gif.select_play(
            [
                ("0022500900", "2026-04-02", bad_first),
                ("0022500901", "2026-04-02", good_second),
            ],
            listed=ids,
            headline_count=5,
            rate=5,
            clip_seconds=9,
            players_meta=players_meta,
        )


def test_select_play_requires_ten_visible_players():
    ids = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
    listed = ids
    players_meta = {str(p): {"name": f"Player {p}", "role": "PG"} for p in listed}
    bad_game = _ten_player_game(ids, moments=200, drop_player=110)

    with pytest.raises(ValueError, match="10-player"):
        gif.select_play(
            [("0022500900", "2026-04-02", bad_game)],
            listed=listed,
            headline_count=5,
            rate=5,
            clip_seconds=9,
            players_meta=players_meta,
        )


def test_gif_end_to_end_from_final_freeze(cleaned, tmp_path):
    ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    extra = """
[versions.final-2]
piles = ["training", "middle"]
random_start = 2
[versions.final-3]
piles = ["training", "middle"]
random_start = 3
[final]
versions = ["final-1", "final-2", "final-3"]
no_ball = "final-no-ball"
scrambled = "final-scrambled"
gif_version = "final-1"
square_feet = 3
"""
    Path("settings.toml").write_text(Path("settings.toml").read_text() + extra)
    paths = cleaned(
        [
            ("2026-02-01", _ten_player_game(ids), "0022500001"),
            ("2026-03-25", _ten_player_game(ids), "0022500002"),
            ("2026-04-03", _ten_player_game(ids), "0022500003"),
            ("2026-04-20", _ten_player_game(ids), "0042500001"),
        ]
    )
    players_file = Path("data/clean/players.json")
    players_file.write_text(
        json.dumps(
            {
                str(pid): {"name": f"Player {pid}", "roles": {"PG": 1}, "role": "PG"}
                for pid in ids
            }
        )
    )
    stamp.write(
        Path("data/clean"),
        stamp.start("clean", [], (Path("data/raw"), "download")),
        [
            *paths,
            Path("data/clean/report.json"),
            Path("data/clean/traded.json"),
            players_file,
        ],
    )
    for version in (
        "final-1",
        "final-2",
        "final-3",
        "final-no-ball",
        "final-scrambled",
    ):
        train.run(version)
    final.run(rehearse=False)

    out_path = tmp_path / "demo.gif"
    summary = gif.run(out=out_path)
    assert out_path.exists()
    assert out_path.stat().st_size > 1000
    assert summary["game_id"] == "0022500003"
    assert summary["player_id"] == ids[0]
    with Image.open(out_path) as img:
        assert img.format == "GIF"
        assert getattr(img, "n_frames", 1) > 10
        assert img.info.get("loop") == 0
