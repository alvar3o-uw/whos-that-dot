import numpy as np
import pytest

from whos_that_dot import final_eval as evaluate


def test_scrambled_accuracy_keeps_games_together():
    scores = {(1, 10): True, (1, 20): False, (2, 10): 0.125}
    result = evaluate.bootstrap_accuracy(scores)
    assert result == {
        "accuracy": 0.375,
        "low": 0.125,
        "high": 0.5,
        "player_games": 3,
        "games": 2,
    }
    assert evaluate.bootstrap_accuracy(dict(reversed(scores.items()))) == result


def test_draw_count_and_seed():
    scores = {(1, 10): False, (2, 10): True}
    # Two games per draw. Seed 42 picks (1, 2), (2, 1), seed 1 picks (1, 2), (2, 2).
    default = evaluate.bootstrap_accuracy(scores, draws=2)
    assert default["low"] == default["high"] == 0.5
    other = evaluate.bootstrap_accuracy(scores, draws=2, seed=1)
    assert (other["low"], other["high"]) == pytest.approx((0.5125, 0.9875))


def test_remove_ball_pairs_shared_player_games():
    new = {(1, 1): True, (1, 2): True, (2, 1): False, (3, 1): True}
    old = {(1, 1): False, (1, 2): True, (2, 1): True, (2, 3): False}
    assert evaluate.bootstrap_diff(new, old) == {
        "points": 0.0,
        "low": -1.0,
        "high": 0.5,
        "player_games": 3,
        "games": 2,
    }


def test_three_starts_share_examples_before_averaging():
    starts = [
        {(1, 1): True, (1, 2): True, (2, 1): True, (3, 1): False},
        {(1, 1): False, (1, 2): True, (2, 1): False, (3, 1): True},
        {(1, 1): False, (1, 2): False, (2, 1): False},
    ]
    assert evaluate.multi_start_summary(starts) == {
        "mean": pytest.approx(4 / 9),
        "low": pytest.approx(1 / 3),
        "high": 0.5,
        "starts": [1.0, 1 / 3, 0.0],
        "min": 0.0,
        "max": 1.0,
        "spread": 1.0,
        "player_games": 3,
        "games": 2,
    }


def test_headline_excludes_player_101_on_both_sides():
    scores = np.zeros((3, 2, 101))
    scores[0, :, 99] = [0, 7]
    scores[0, :, 0] = [5, 1]
    scores[0, :, 100] = [9, 9]
    scores[1, :, 100] = [8, 8]
    scores[2, :, 99] = [4, 4]
    headline, full = evaluate.headline_and_full(
        scores, np.array([99, 100, 0]), ["a", "a", "b"], list(range(10, 111))
    )
    assert headline == {("a", 109): True, ("b", 10): False}
    assert full == {("a", 109): False, ("a", 110): True, ("b", 10): False}


def test_roles_count_unseen_candidates_and_exclude_outsiders():
    listed = [11, 22, 33, 44, 55, 66, 77]
    roles = {"11": "G", 22: "F", 33: "G", "44": None, 66: "G", 77: "G"}
    scores = np.array(
        [
            [[4, 10, 2, 12, 13, 1, 15], [0, 0, 1, 0, 0, 0, 0]],
            [[5, 10, 2, 12, 13, 1, 15], [0, 0, 2, 0, 0, 0, 0]],
            [[9, 1, 2, 3, 4, 5, 6], [0, 0, 0, 0, 0, 0, 0]],
        ]
    )
    scores = np.concatenate([scores, np.zeros_like(scores)])
    result = evaluate.same_role_only(
        scores,
        np.array([0, 2, 1, 3, 4, 6]),
        [1, 2, 1, 3, 4, 5],
        listed,
        roles,
        first_players=6,
    )
    assert result == {
        "overall": {
            "accuracy": 2 / 3,
            "low": 0.0,
            "high": 1.0,
            "player_games": 3,
            "games": 2,
        },
        "eligible_players": 4,
        "unranked_players": 2,
        "by_role": {
            "G": {
                "players": 3,
                "player_games": 2,
                "chance": 1 / 3,
                "accuracy": 0.5,
                "low": 0.0,
                "high": 1.0,
            },
            "F": {
                "players": 1,
                "player_games": 1,
                "chance": 1.0,
                "accuracy": 1.0,
                "low": 1.0,
                "high": 1.0,
            },
        },
    }


def test_changed_teams_counts_distinct_traded_players_on_each_side():
    old = {(1, 101): True, (2, 101): False, (2, 1): True}
    new = {(3, 101): False, (3, 102): False, (3, 1): True}
    assert evaluate.changed_teams(old, new, ["101", 102, 103]) == {
        "old_team": {
            "accuracy": 0.5,
            "low": 0.0,
            "high": 1.0,
            "player_games": 2,
            "games": 2,
        },
        "new_team": {
            "accuracy": 0.0,
            "low": 0.0,
            "high": 0.0,
            "player_games": 2,
            "games": 1,
        },
        "traded_players_in_old": 1,
        "traded_players_in_new": 2,
        "gap": 0.5,
    }


@pytest.mark.parametrize(
    "name,args",
    [
        ("bootstrap_accuracy", ({},)),
        ("bootstrap_diff", ({(1, 1): True}, {(1, 2): False})),
        ("multi_start_summary", ([],)),
        ("multi_start_summary", ([{(1, 1): True}, {(2, 1): True}],)),
        ("changed_teams", ({(1, 1): True}, {(2, 2): True}, [1])),
        ("changed_teams", ({(1, 1): True}, {(2, 2): True}, [2])),
    ],
)
def test_undefined_estimates_raise(name, args):
    with pytest.raises(ValueError):
        getattr(evaluate, name)(*args)


def test_changed_teams_filters_each_player_to_own_old_games():
    # Player 10 played old game g1; player 20 played old game g2.
    # Player 10 appearing in g2 (for their new team) must NOT count as old-team.
    traded = {
        "10": {"old_games": ["g1"]},
        "20": {"old_games": ["g2"]},
    }
    old_correct = {
        ("g1", 10): True,
        ("g2", 10): False,
        ("g2", 20): True,
    }
    new_correct = {
        ("g3", 10): True,
        ("g1", 10): False,
        ("g3", 20): False,
    }
    result = evaluate.changed_teams(old_correct, new_correct, traded, draws=100)
    assert result["old_team"]["accuracy"] == pytest.approx(1.0)
    assert result["old_team"]["player_games"] == 2
    assert result["new_team"]["accuracy"] == pytest.approx(0.5)
    assert result["new_team"]["player_games"] == 2
