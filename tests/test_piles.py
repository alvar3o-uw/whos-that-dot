import numpy as np
import pytest

from whos_that_dot import stamp


@pytest.mark.parametrize("name", ["last", "playoffs", "other"])
def test_closed(name):
    from whos_that_dot import piles

    with pytest.raises(
        ValueError,
        match=name
        if name == "other"
        else f"{name} stays closed until the final scoring",
    ):
        piles.games([], name, stamp.settings("clean"))


def test_open_by_saved_id_and_day(tmp_path):
    from whos_that_dot import piles

    outputs = [tmp_path / "report.json"]
    for name, number, day, x in [
        ("z", "0020000001", "2026-01-19", 1),
        ("a", "0020000002", "2026-03-20", 2),
        ("m", "0020000003", "2026-04-01", 3),
        ("l", "0020000004", "2026-04-02", object()),
        ("p", "0040000001", "2026-01-19", object()),
        ("q", "0050000002", "2026-04-01", object()),
        ("o", "0020000005", "2026-04-13", object()),
    ]:
        path = tmp_path / f"{name}.npz"
        np.savez(path, game_id=number, date=day, players=x)
        outputs.append(str(path))
    for name, expected in [("training", [("a", 2), ("z", 1)]), ("middle", [("m", 3)])]:
        games = piles.games(outputs, name, stamp.settings("clean"))
        assert [(path.stem, data["players"].item()) for path, data in games] == expected
