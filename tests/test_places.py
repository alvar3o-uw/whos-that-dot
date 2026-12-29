import numpy as np
import pytest

from whos_that_dot.places import count, scores


def test_count_by_player_and_game():
    # 40 ft squares, left to right from the bottom row. Cuts at x=-7,33 and y=15.
    first = np.array([[[-47, -25, 0, 0], [-7, 15, 0, 0], [33, 14, 0, 0]]])
    second = np.array([[[47, 25, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0]]])
    expected = [[0, 2, 0, 0, 0, 1], [1, 0, 1, 0, 1, 0], [0] * 6]
    together = count(np.concatenate([first, second]), np.array([1, 0]), 3, 40)
    np.testing.assert_array_equal(together, expected)
    separate = count(first, [1], 3, 40) + count(second, [0], 3, 40)
    np.testing.assert_array_equal(separate, expected)


@pytest.mark.parametrize("feet", [3, 5, 8])
def test_past_edges(feet):
    clips = np.array([[[-60, -30, 0, 0], [60, 30, 0, 0]]])
    squares = {3: 32 * 17, 5: 19 * 10, 8: 12 * 7}[feet]
    expected = np.zeros((1, squares))
    expected[0, 0] = expected[0, -1] = 1
    np.testing.assert_array_equal(count(clips, [0], 1, feet), expected)


def test_empty_square_and_few_clips():
    # Two squares at 50 ft. Both players have only visited the left one.
    table = np.array([[1, 0], [4, 0]])
    clips = np.array([[[-20, 0, 0, 0], [20, 0, 0, 0], [20, 0, 0, 0]]])
    expected = [[np.log(2 / 3) + 2 * np.log(1 / 3), np.log(5 / 6) + 2 * np.log(1 / 6)]]
    np.testing.assert_allclose(scores(clips, table, 50), expected)


def test_different_places_tell_players_apart():
    clips = np.array([[[-20, 0, 0, 0]], [[20, 0, 0, 0]]])
    table = count(clips, [0, 1], 2, 5)
    assert scores(clips, table, 5).argmax(axis=1).tolist() == [0, 1]


def test_same_places_tie_even_with_different_ball_positions():
    clips = np.array([[[10, 2, 20, 0]], [[10, 2, 40, 5]]])
    table = count(clips, [0, 1], 2, 8)
    # One visit and 84 squares for each player.
    np.testing.assert_allclose(scores(clips, table, 8), np.full((2, 2), np.log(2 / 85)))
