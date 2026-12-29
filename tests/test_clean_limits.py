import json

import numpy as np
import pytest
from test_clean import CLEAN, FIRST, ROOT, clean, game, row
from test_clean import archive as archive  # noqa: PLC0414
from test_traded import OLD, TRADED, season

DAY = "2026-01-19"
BAD = "0020000002"


def test_missing_coordinates_count_as_appearance(archive):
    season(archive, old=2)
    rows = [row(0, 1), row(200, 2)]
    for moment in rows:
        player = moment["home_players"][0]
        player.update(player_id=11, team_id=30)
        del player["xyz"]
    game(archive, "2026-01-20", OLD[2], rows)

    output = clean(archive)
    assert "1 traded players, 3 old-team games" in output
    trades = json.loads(TRADED.read_text())
    assert trades["players"]["11"]["old_games"] == OLD
    assert trades["games"] == sorted(OLD)
    with np.load(CLEAN / f"{OLD[2]}.npz") as data:
        assert data["appeared"].dtype == np.bool_
        assert data["appeared"][data["player_ids"] == 11].item()


@pytest.mark.parametrize(
    "case", ["players", "moments", "player_id", "team_id", "metadata"]
)
def test_refuse_one_game(archive, case):
    game(archive, DAY, FIRST)
    rows = [row(0, 1), row(200, 2)]
    player = rows[-1]["home_players"][0]
    reason = "too many players or moments"
    if case == "players":
        rows[-1]["home_players"] = [dict(player, player_id=i) for i in range(101)]
    elif case == "moments":
        rows = [row(ms, 1, period) for period in range(1, 5) for ms in (0, 10_000_000)]
    else:
        reason = "ID"
        if case == "metadata":
            del player["team_id"]
            archive.writestr(
                f"{ROOT}/{DAY}/{BAD}/metadata.json",
                json.dumps({"game": {"homeTeam": {"teamId": 10**25}}}),
            )
        else:
            player[case] = 10**25
    game(archive, DAY, BAD, rows)

    output = clean(archive)
    assert f"{BAD}: refused: {reason}" in output
    assert (CLEAN / f"{FIRST}.npz").exists()
    assert (CLEAN / "stamp.json").exists()
