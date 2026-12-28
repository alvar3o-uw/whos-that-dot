"""Cut cleaned games into clips of one player and the ball."""

import numpy as np


def cut(game, rules, rate, step_seconds):
    """Return clips [N, moments, (player x, y, ball x, y)], player ids and starts.

    Each player's clips are at least step_seconds apart, in time order.
    """
    length = rules["clip_seconds"] * rate
    step = step_seconds * rate
    needed = rules["minimum_share_seen"] * length - 1e-9
    tick = -np.diff(game["clock"], prepend=np.nan) * rate
    same_period = np.diff(game["period"], prepend=-1) == 0
    # A running clock drops by about one moment, give or take rounding.
    usable = (tick > 0.25) & (tick < 2.25) & same_period
    usable &= np.isfinite(game["ball"]).all(axis=1)
    ball_ok = windows(game["ball_seen"], length) >= needed
    clips, players, starts = [], [], []
    for player, track, seen in zip(
        game["player_ids"], game["players"], game["players_seen"], strict=True
    ):
        here = usable & np.isfinite(track).all(axis=1)
        valid = (windows(here, length) == length) & ball_ok
        valid &= windows(seen, length) >= needed
        free = 0
        for start in np.flatnonzero(valid):
            if start < free:
                continue
            free = start + step
            moments = slice(start, start + length)
            clip = np.concatenate([track[moments], game["ball"][moments]], axis=1)
            # Turn the court half a circle when the ball is on the left.
            clips.append(-clip if clip[:, 2].mean() < 0 else clip)
            players.append(player)
            starts.append(start)
    return (
        np.array(clips, dtype=np.float32).reshape(-1, length, 4),
        np.array(players, dtype=np.int64),
        np.array(starts, dtype=np.int64),
    )


def windows(flags, length):
    """Count the true moments in the window that starts at each moment."""
    total = np.concatenate([[0], np.cumsum(flags)])
    return total[length:] - total[:-length]
