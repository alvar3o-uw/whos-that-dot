import json

import pytest
from test_clean import CLEAN, clean, game, row
from test_clean import archive as archive  # noqa: PLC0414

TRADED = CLEAN / "traded.json"
OLD = ["0020000030", "0020000040", "0020000020"]
EMPTY = {"players": {}, "games": []}


def appearance(file, day, number, team, players=(11,)):
    rows = [row(0, 1), row(200, 2)]
    for moment in rows:
        moment["home_players"] = [
            dict(moment["home_players"][0], team_id=team, player_id=p) for p in players
        ]
    game(file, day, number, rows)


def season(file, old=3, new=15, players=(11,)):
    for number in reversed(OLD[:old]):
        day = "2026-01-20" if number == OLD[2] else "2026-01-19"
        appearance(file, day, number, 30, players)
    for i in range(new):
        appearance(file, "2026-04-01", f"00200001{i:02}", 10, players)


@pytest.mark.parametrize("old,new", [(2, 15), (3, 14)])
def test_below_limits(archive, old, new):
    season(archive, old, new)
    clean(archive)
    assert json.loads(TRADED.read_text()) == EMPTY


def test_shared_old_games_at_limits(archive):
    season(archive, players=(11, 12))
    output = clean(archive)
    trade = {"old_team": 30, "new_team": 10, "old_games": OLD}
    assert json.loads(TRADED.read_text()) == {
        "players": {"11": trade, "12": trade},
        "games": ["0020000020", "0020000030", "0020000040"],
    }
    assert "2 traded players" in output and "3 old-team games" in output


def test_three_teams(archive):
    season(archive)
    appearance(archive, "2026-03-20", "0020000050", 50)
    clean(archive)
    assert json.loads(TRADED.read_text()) == EMPTY


@pytest.mark.parametrize("mode", ["bench", "stopped"])
def test_no_running_position(archive, mode):
    season(archive, old=2)
    rows = [row(0, 1), row(200, 2), dict(row(400, 3), game_clock_ms=9800)]
    for moment in rows:
        moment["home_players"][1].update(player_id=11, team_id=30)
    rows[-1]["home_players"][1]["on_court"] = mode == "stopped"
    game(archive, "2026-01-20", OLD[2], rows)
    clean(archive)
    assert json.loads(TRADED.read_text()) == EMPTY


@pytest.mark.parametrize(
    "day,number", [("2026-04-02", "0020000050"), ("2026-03-22", "0040000050")]
)
def test_excluded_game(archive, day, number):
    season(archive, new=14)
    appearance(archive, day, number, 10)
    clean(archive)
    assert json.loads(TRADED.read_text()) == EMPTY
