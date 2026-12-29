import json

import numpy as np
import pytest


@pytest.mark.parametrize("name", ["last", "playoffs", "other"])
def test_closed(name):
    from whos_that_dot import piles

    with pytest.raises(
        ValueError,
        match=name
        if name == "other"
        else f"{name} stays closed until the final scoring",
    ):
        piles.games([], name)


def test_opens_only_the_pile_asked_for(tmp_path):
    from whos_that_dot import piles

    saved = {
        "training": ["0020000002", "0020000001", "0020000009"],
        "middle": ["0020000003"],
        "last": ["0020000004"],
        "playoffs": ["0040000001"],
    }
    report = tmp_path / "report.json"
    report.write_text(json.dumps({k: {"saved": v} for k, v in saved.items()}))
    outputs = [report, tmp_path / "traded.json"]
    for number in ("0020000001", "0020000002", "0020000003"):
        outputs.append(str(tmp_path / f"{number}.npz"))
        np.savez(outputs[-1], players=int(number))
    # 9 was taken out of the outputs; the unreadable ones are other piles' games.
    for number in ("0020000004", "0040000001", "0020000009"):
        path = tmp_path / f"{number}.npz"
        path.write_bytes(b"never open this")
        if number != "0020000009":
            outputs.append(path)
    for name, expected in [("training", [20000001, 20000002]), ("middle", [20000003])]:
        games = piles.games(outputs, name)
        assert [data["players"].item() for _, data in games] == expected
