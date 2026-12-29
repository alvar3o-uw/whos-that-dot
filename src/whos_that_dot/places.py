"""Guess players from their positions on the turned court."""

from math import ceil

import numpy as np


def _squares(clips, feet):
    """Number squares left to right from the bottom row, keeping short edges."""
    columns = ceil(94 / feet)
    rows = ceil(50 / feet)
    x = np.floor((clips[:, :, 0] + 47) / feet)
    y = np.floor((clips[:, :, 1] + 25) / feet)
    column = np.clip(x, 0, columns - 1).astype(int)
    row = np.clip(y, 0, rows - 1).astype(int)
    return row * columns + column, rows * columns


def count(clips, places, players, feet):
    """Count moments per player and square, using each clip's player list position."""
    squares, size = _squares(clips, feet)
    # Each player has a block of consecutive squares in the flattened table.
    indices = np.asarray(places)[:, None] * size + squares
    totals = np.bincount(indices.ravel(), minlength=players * size)
    return totals.reshape(players, size)


def scores(clips, table, feet):
    """Sum log probabilities per clip and player, adding one visit per square."""
    squares, size = _squares(clips, feet)
    probabilities = (table + 1) / (table.sum(axis=1, keepdims=True) + size)
    log_probabilities = np.log(probabilities)
    result = np.empty((len(clips), len(table)))
    for player, log_map in enumerate(log_probabilities):
        result[:, player] = log_map[squares].sum(axis=1)
    return result
