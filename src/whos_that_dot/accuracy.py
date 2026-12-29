"""Score the guesses. Every table is NumPy, so this needs no PyTorch."""


def accuracy(clip_scores, real_players):
    """Return the share of player-games whose real player has the highest total.

    clip_scores is [player-games, clips, players]; real_players holds positions.
    """
    totals = clip_scores.sum(axis=1)
    picks = totals.argmax(axis=1)
    return (picks == real_players).mean()
