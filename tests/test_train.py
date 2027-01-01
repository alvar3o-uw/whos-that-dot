import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
from conftest import made_up_game, wander

from whos_that_dot import stamp

CALM, CIRCLING = wander(0), wander(2)


def train(status=0, version=None):
    command = ["whos-that-dot", "train"]
    if version:
        command += ["--version", version]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    assert result.returncode == status, result.stderr
    if status:
        assert len(result.stderr.splitlines()) == 1
    return result.stdout + result.stderr


@pytest.mark.parametrize("version", ["base", "nudged", "old-design"])
def test_learns_two_players_who_move_differently(cleaned, version):
    cleaned([("2026-01-19", made_up_game({7: CALM, 9: CIRCLING}))])
    output = train(version=version)
    [run] = Path("runs").iterdir()
    assert run.name in output
    stamp.check(run, "train")

    import torch

    from whos_that_dot.clips import cut
    from whos_that_dot.train import load

    fresh = made_up_game({9: wander(2, 1000), 7: wander(0, 1000)})
    network, players = load(run)
    rules = stamp.settings("train")
    clips, real, _ = cut(fresh, rules, 5, 9)
    with torch.no_grad():
        guesses = network(torch.from_numpy(clips)).argmax(1)
    assert [players[g] for g in guesses] == list(real)
    record = json.loads((run / "run.json").read_text())
    assert record["version"] == version
    assert record["settings"]["steps"] == 60
    assert record["code_version"]


def newest():
    [run] = Path("runs").iterdir()
    return run, json.loads((run / "run.json").read_text())


def change_setting(old, new):
    settings = Path("settings.toml")
    assert old in settings.read_text()
    settings.write_text(settings.read_text().replace(old, new))


def test_opens_only_training_games_and_ranks_everyone(cleaned):
    shorter = CALM.copy()
    shorter[300:] = np.nan
    training = made_up_game({9: CALM, 5: shorter, 7: CIRCLING, 6: CALM})
    paths = cleaned(
        [
            ("2026-03-20", training),
            ("2026-03-21", None),
            ("2026-04-02", None),
            ("2026-03-20", None, "0040000001"),
        ]
    )
    train()
    run, record = newest()
    # 6, 7 and 9 tie on usable seconds, so their IDs decide.
    assert record["players"] == [6, 7, 9, 5]
    assert record["games"] == ["0000000000"]
    inputs = json.loads((run / "stamp.json").read_text())["inputs"]
    assert set(inputs) == {
        str(paths[0]),
        "data/clean/report.json",
        "data/clean/traded.json",
    }


def test_never_opens_old_team_games(cleaned):
    game = made_up_game({7: CALM, 9: CIRCLING})
    cleaned([("2026-01-19", None), ("2026-01-20", game)], old=["0000000000"])
    assert "1 old-team games left out" in train()
    assert newest()[1]["games"] == ["0000000001"]


def test_needs_enough_games_and_minutes(cleaned):
    change_setting("fewest_games = 1", "fewest_games = 15")
    change_setting("fewest_minutes = 0", "fewest_minutes = 50")
    # 24 clips in 13 games and 11 in two make 334, just over 50 minutes.
    # Player 3 gets 336 clips, but in 14 games.
    moments, last = 1 + 24 * 45, 1 + 11 * 45
    track = wander(0, 0, moments)
    games = []
    for i in range(15):
        enough, one_less = track.copy(), track.copy()
        if i >= 13:
            enough[last:] = np.nan
            one_less[last - (i == 14) :] = np.nan
        tracks = {7: enough, 8: one_less, 9: track}
        if i < 14:
            tracks[3] = track
        games.append(("2026-02-01", made_up_game(tracks, moments)))
    cleaned(games)
    train()
    assert newest()[1]["players"] == [9, 7]


def test_saves_where_each_player_stood(cleaned):
    cleaned([("2026-01-19", made_up_game({7: CALM, 9: CALM - [30, 0]}))])
    train()
    run, record = newest()
    with np.load(run / "places.npz") as saved:
        tables = dict(saved)
    assert set(tables) == {"3", "5", "8"}
    for table in tables.values():
        assert len(table) == 2
        assert table.sum() == record["clips"] * 45
        # They never stood in the same square.
        assert not (table[0] * table[1]).any()
    stamp.check(run, "train")
    (run / "places.npz").write_bytes(b"changed")
    with pytest.raises(stamp.Stale, match="whos-that-dot train$"):
        stamp.check(run, "train")


def test_refuses_to_train_without_training_games(cleaned):
    cleaned([("2026-03-21", made_up_game({7: CALM, 9: CIRCLING}))])
    assert "training" in train(1).lower()
    assert not Path("runs").exists()


def test_stale_games(cleaned):
    [path] = cleaned([("2026-01-19", made_up_game({7: CALM, 9: CIRCLING}))])
    path.write_bytes(b"changed")
    assert train(1).endswith("Run whos-that-dot clean\n")


@pytest.mark.parametrize("change", ["setting", "weights"])
def test_run_goes_stale(cleaned, change):
    cleaned([("2026-01-19", made_up_game({7: CALM, 9: CIRCLING}))])
    train()
    [run] = Path("runs").iterdir()
    if change == "setting":
        settings = Path("settings.toml")
        settings.write_text(
            settings.read_text().replace("clip_seconds = 9", "clip_seconds = 8")
        )
    else:
        (run / "weights.pt").write_bytes(b"changed")
    with pytest.raises(stamp.Stale, match="whos-that-dot train$"):
        stamp.check(run, "train")


def test_ignores_unlisted_training_game(cleaned):
    [game] = cleaned([("2026-01-19", made_up_game({7: CALM, 9: CIRCLING}))])
    game.with_name("backup.npz").write_bytes(game.read_bytes())
    assert "from 1 games" in train()


def test_every_version_lists_the_same_players(cleaned):
    # 6 has 315 usable moments: seven 9-second clips or ten 6-second ones.
    # 5 has two stretches of 170: six clips or ten, so 6 seconds would tie them.
    long, split = CALM.copy(), CALM.copy()
    long[1 + 7 * 45 :] = np.nan
    split[1 + 170 : 200] = np.nan
    split[200 + 170 :] = np.nan
    first = made_up_game({5: split, 6: long, 7: CALM})
    second = made_up_game({7: CALM, 8: CIRCLING})
    cleaned([("2026-01-19", first), ("2026-01-20", second)])
    lists = []
    for version in ("base", "shorter", "half"):
        train(version=version)
        for path in Path("runs").iterdir():
            record = json.loads((path / "run.json").read_text())
            if record["version"] == version:
                lists.append(record["players"])
    # Player 8 only played the game that `half` leaves out.
    assert lists == [[7, 8, 6, 5]] * 3


def test_trains_on_every_second_game_by_date(cleaned):
    game = made_up_game({7: CALM, 9: CIRCLING})
    # Numbers run against the dates, and the old-team game doesn't count.
    days = ["2026-02-05", "2026-02-04", "2026-02-03", "2026-02-02", "2026-02-01"]
    cleaned([(day, game) for day in days], old=["0000000003"])
    train(version="half")
    assert newest()[1]["games"] == ["0000000004", "0000000001"]


def test_nudges_move_the_dot_and_the_ball_together():
    import torch

    from whos_that_dot.train import nudge

    torch.manual_seed(0)
    clips = torch.zeros(500, 45, 4)
    clips[..., 0], clips[..., 2] = 30, 20
    before = clips.clone()
    moved = nudge(clips)
    assert torch.equal(clips, before)
    places = moved.mean(dim=1)
    # At 0 ft the stretch does nothing, so this is the shift: up to a foot.
    assert 0.9 < places[:, 1].abs().max() < 1.1
    assert (places[:, 1] - places[:, 3]).abs().max() < 0.1
    # The 10 ft between them stretches by up to 3%, differently in each clip.
    apart = places[:, 0] - places[:, 2]
    assert 9.6 < apart.min() < 9.8
    assert 10.2 < apart.max() < 10.4
    # About an inch of wobble from moment to moment.
    assert 0.07 < moved.std(dim=1).mean() < 0.09


def test_refuses_an_unknown_version(cleaned):
    cleaned([("2026-01-19", made_up_game({7: CALM, 9: CIRCLING}))])
    assert "nonsense" in train(1, "nonsense")
    assert not Path("runs").exists()


def test_final_versions_train_on_training_and_middle_only(cleaned):
    g1 = made_up_game({7: CALM, 9: CIRCLING})
    g2 = made_up_game({7: wander(0, 50), 9: wander(2, 50)})
    cleaned(
        [
            ("2026-01-19", g1),
            ("2026-01-20", None),
            ("2026-03-21", g2),
            ("2026-04-02", None),
            ("2026-04-15", None, "0040000001"),
        ],
        old=["0000000001"],
    )
    train(version="final-1")
    _, rec1 = newest()
    assert rec1["games"] == ["0000000000", "0000000002"]

    train(version="final-no-ball")
    train(version="final-scrambled")
    lists = [
        json.loads((run / "run.json").read_text())["players"]
        for run in Path("runs").iterdir()
    ]
    assert len(lists) == 3
    assert lists[0] == lists[1] == lists[2]


def test_final_refuses_locked_pile(cleaned):
    cleaned([("2026-01-19", made_up_game({7: CALM, 9: CIRCLING}))])
    assert "closed" in train(1, "bad-pile").lower()
    assert not Path("runs").exists()


def test_no_ball_network_ignores_ball_changes(cleaned):
    import torch

    from whos_that_dot.train import load

    cleaned(
        [
            ("2026-01-19", made_up_game({7: CALM, 9: CIRCLING})),
            ("2026-03-21", made_up_game({7: wander(0, 50), 9: wander(2, 50)})),
        ]
    )
    train(version="final-no-ball")
    run, _ = newest()
    network, _ = load(run)
    sample = torch.zeros(4, 45, 4)
    sample[..., :2] = torch.randn(4, 45, 2)
    other = sample.clone()
    other[..., 2:] = torch.randn(4, 45, 2) * 50
    with torch.no_grad():
        assert torch.allclose(network(sample), network(other))
