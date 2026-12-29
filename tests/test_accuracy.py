import numpy as np
import pytest

from whos_that_dot.accuracy import accuracy

# Two player-games, two clips each, three players. Totals worked out by hand:
# [7, 8, 3] picks player 1 and [5, 4, 6] picks player 2.
CLIP_SCORES = np.array([[[1, 5, 2], [6, 3, 1]], [[2, 1, 4], [3, 3, 2]]])


@pytest.mark.parametrize(
    ("real_players", "share"),
    [([1, 2], 1), ([0, 0], 0), ([1, 0], 0.5)],
    ids=["all right", "all wrong", "half right"],
)
def test_share_of_right_picks(real_players, share):
    assert accuracy(CLIP_SCORES, np.array(real_players)) == share


def test_the_total_decides_when_most_clips_disagree():
    # Player 0 wins two of three clips, but the totals are [6, 9].
    clip_scores = np.array([[[3, 2], [3, 2], [0, 5]]])
    assert accuracy(clip_scores, np.array([1])) == 1
    assert accuracy(clip_scores, np.array([0])) == 0
