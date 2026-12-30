import json

import numpy as np
import pytest
from test_clean import CLEAN, FIRST, clean, game, row
from test_clean import archive as archive  # noqa: PLC0414

REPORT = CLEAN / "report.json"


def frame(ms, x, moving=3, total=10):
    sample = row(ms, x)
    players = [
        dict(sample["home_players"][0], player_id=i, xyz=[x if i < moving else 0, i, 6])
        for i in range(total)
    ]
    sample["home_players"] = players[:5]
    sample["away_players"] = [dict(p, team_id=20) for p in players[5:]]
    return sample


def test_replay_overwriting_a_moving_slot(archive):
    rows = [frame(0, 0), frame(200, 1), frame(280, 12), frame(400, 2)]
    game(archive, "2026-02-03", FIRST, rows)
    output = clean(archive)
    with np.load(CLEAN / f"{FIRST}.npz") as data:
        np.testing.assert_equal(
            data["players"],
            [[[x, i] for x in ([0, 1, 2] if i < 3 else [0, 0, 0])] for i in range(10)],
        )
        np.testing.assert_equal(data["ball"], [[2, 0], [2, 1], [2, 2]])
        np.testing.assert_allclose(data["clock"], [10, 9.8, 9.6])
    repair = "dropped 1 out-of-place frame"
    assert json.loads(REPORT.read_text())["training"]["repaired"] == {FIRST: [repair]}
    assert [line for line in output.splitlines() if "out-of-place" in line] == [
        f"{repair}, see {REPORT}"
    ]


@pytest.mark.parametrize(
    "ms,x,after,moving,total",
    [
        pytest.param(280, 6, 11, 3, 10, id="fast-cut"),
        pytest.param(280, 2, 1, 3, 10, id="small-movement"),
        pytest.param(280, 6, 1, 2, 5, id="two-jumpers"),
        pytest.param(280, 6, 1, 3, 11, id="under-30-percent"),
        pytest.param(400, 6, 1, 3, 10, id="normal-spacing"),
    ],
)
def test_keep_frame(archive, ms, x, after, moving, total):
    rows = [
        frame(0, 0, moving, total),
        frame(200, 1, moving, total),
        frame(ms, x, moving, total),
        frame(600, after, moving, total),
    ]
    game(archive, "2026-02-03", FIRST, rows)
    output = clean(archive)
    with np.load(CLEAN / f"{FIRST}.npz") as data:
        assert data["players"][0, round(ms / 200), 0] == x
    assert not json.loads(REPORT.read_text())["training"]["repaired"]
    assert "out-of-place" not in output
