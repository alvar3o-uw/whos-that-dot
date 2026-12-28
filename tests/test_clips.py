import numpy as np
from conftest import made_up_game

from whos_that_dot.clips import cut

RULES = {"clip_seconds": 9, "minimum_share_seen": 0.6}
NAN = float("nan")


def game(moments=91):
    """Player 7 walks along the court; player 8 stands still."""
    walk = np.stack([np.arange(moments) / 10, np.full(moments, 3)], axis=1)
    return made_up_game({7: walk, 8: np.ones((moments, 2))}, moments)


def starts(game, player=7, step=9):
    _, players, first = cut(game, RULES, 5, step)
    return list(first[players == player])


def test_clip_content():
    clips, players, first = cut(game(), RULES, 5, 9)
    assert clips.shape == (4, 45, 4)
    assert list(players) == [7, 7, 8, 8]
    assert list(first) == [1, 46, 1, 46]
    np.testing.assert_allclose(clips[0, 0], [0.1, 3, 20, 0], rtol=1e-6)
    np.testing.assert_allclose(clips[0, -1], [4.5, 3, 20, 0], rtol=1e-6)


def test_clips_can_overlap_for_training():
    assert starts(game(), step=3) == [1, 16, 31, 46]


def test_clock_must_run():
    stopped = game()
    stopped["clock"][20:] += 0.2  # moment 20 shows the same time as moment 19
    assert starts(stopped) == [21]
    unknown = game()
    unknown["clock"][20] = NAN
    assert starts(unknown) == [22]


def test_never_crosses_a_period():
    split = game()
    split["period"][46:] = 2  # the clock itself keeps running
    assert starts(split) == [1]


def test_player_and_ball_are_there_throughout():
    away = game()
    away["players"][0, 20] = NAN
    assert starts(away) == [
        21,
    ]
    assert starts(away, player=8) == [1, 46]
    no_ball = game()
    no_ball["ball"][20] = NAN
    assert starts(no_ball) == starts(no_ball, player=8) == [21]


def test_share_really_seen():
    for key in ("players_seen", "ball_seen"):
        for hidden, expected in ((18, [1]), (19, [])):
            joined = game(46)
            joined[key][..., 5 : 5 + hidden] = False  # 27 of 45 seen is 60%
            assert starts(joined) == expected


def test_court_is_turned_by_the_ball_alone():
    left = game()
    left["ball"] = left["ball"] * [-1, 1] + [0, 4]
    clips, _, _ = cut(left, RULES, 5, 9)
    np.testing.assert_allclose(clips[0, 0], [-0.1, -3, 20, -4], rtol=1e-6)


def test_other_players_never_change_a_clip():
    changed = game()
    changed["players"][1] = -40
    changed["players_seen"][1] = False
    np.testing.assert_equal(
        cut(changed, RULES, 5, 9)[0][:2], cut(game(), RULES, 5, 9)[0][:2]
    )
