"""Evaluate saved guesses using whole-game confidence intervals."""

import numpy as np


def bootstrap_accuracy(correct_by_key, *, draws=10_000, seed=42):
    """Resample games as units, weighting each player-game equally."""
    if not correct_by_key:
        raise ValueError("No player-games")

    totals = {}
    counts = {}
    for (game, _), score in correct_by_key.items():
        totals[game] = totals.get(game, 0.0) + float(score)
        counts[game] = counts.get(game, 0) + 1

    games = sorted(totals, key=repr)
    scores = np.array([totals[game] for game in games])
    sizes = np.array([counts[game] for game in games])
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(games), size=(draws, len(games)))
    means = scores[samples].sum(axis=1) / sizes[samples].sum(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "accuracy": float(scores.sum() / len(correct_by_key)),
        "low": float(low),
        "high": float(high),
        "player_games": len(correct_by_key),
        "games": len(games),
    }


def bootstrap_diff(new_by_key, old_by_key, *, draws=10_000, seed=42):
    """Pair guesses before resampling so both sides see the same games."""
    differences = {
        key: float(score) - float(old_by_key[key])
        for key, score in new_by_key.items()
        if key in old_by_key
    }
    result = bootstrap_accuracy(differences, draws=draws, seed=seed)
    return {"points": result.pop("accuracy"), **result}


def multi_start_summary(per_start_correct, *, draws=10_000, seed=42):
    """Measure game uncertainty and variation across training starts separately."""
    starts = list(per_start_correct)
    if not starts:
        raise ValueError("No starts")
    shared = set(starts[0])
    for start in starts[1:]:
        shared.intersection_update(start)
    if not shared:
        raise ValueError("No shared player-games")

    averaged = {
        key: sum(start[key] for start in starts) / len(starts) for key in shared
    }
    result = bootstrap_accuracy(averaged, draws=draws, seed=seed)
    accuracies = [
        float(sum(start[key] for key in shared) / len(shared)) for start in starts
    ]
    return {
        "mean": result.pop("accuracy"),
        **result,
        "starts": accuracies,
        "min": min(accuracies),
        "max": max(accuracies),
        "spread": max(accuracies) - min(accuracies),
    }


def _correct(scores, real, games, listed, candidates):
    """Map the winning column within the candidate set back to a listed index."""
    rows = np.flatnonzero(np.isin(real, candidates))
    winners = candidates[scores[np.ix_(rows, candidates)].argmax(axis=1)]
    return {
        (games[row], listed[real[row]]): bool(winner == real[row])
        for row, winner in zip(rows, winners, strict=True)
    }


def headline_and_full(clip_scores, real_indices, games, listed, *, first_players=100):
    """Sum clip scores before choosing a winner on each list."""
    scores = clip_scores.sum(axis=1)
    indices = np.arange(len(listed))
    headline = _correct(scores, real_indices, games, listed, indices[:first_players])
    full = _correct(scores, real_indices, games, listed, indices)
    return headline, full


def same_role_only(
    clip_scores,
    real_indices,
    games,
    listed,
    roles_by_player,
    *,
    first_players=100,
    draws=10_000,
    seed=42,
):
    """Count all ranked candidates in the headline list, even those without clips."""
    groups = {}
    headline = listed[:first_players]
    for index, player in enumerate(headline):
        role = roles_by_player.get(str(player), roles_by_player.get(int(player)))
        if role is not None:
            groups.setdefault(role, []).append(index)

    scores = clip_scores.sum(axis=1)
    overall = {}
    by_role = {}
    for role, candidates in groups.items():
        correct = _correct(scores, real_indices, games, listed, np.array(candidates))
        if not correct:
            continue
        overall.update(correct)
        summary = bootstrap_accuracy(correct, draws=draws, seed=seed)
        del summary["games"]
        by_role[role] = {
            "players": len(candidates),
            "chance": 1 / len(candidates),
            **summary,
        }

    eligible = sum(map(len, groups.values()))
    return {
        "overall": bootstrap_accuracy(overall, draws=draws, seed=seed),
        "eligible_players": eligible,
        "unranked_players": len(headline) - eligible,
        "by_role": by_role,
    }


def changed_teams(
    old_team_correct, new_team_correct, traded_players, *, draws=10_000, seed=42
):
    """Measure traded players on each team's full list of examples.

    When traded_players is a dict mapping player_id -> {"old_games": [...]},
    each player is counted only in their own old_games on the old-team side
    and excluded from those old_games on the new-team side.
    """
    if isinstance(traded_players, dict):
        old_games_by_player = {
            int(pid): set(info["old_games"])
            if isinstance(info, dict) and "old_games" in info
            else None
            for pid, info in traded_players.items()
        }
    else:
        old_games_by_player = {int(pid): None for pid in traded_players}

    def summarize(correct, *, want_old):
        kept = {}
        for key, score in correct.items():
            game_id, player_id = key[0], int(key[1])
            if player_id not in old_games_by_player:
                continue
            player_old = old_games_by_player[player_id]
            if player_old is not None:
                in_old = game_id in player_old
                if want_old != in_old:
                    continue
            kept[key] = score
        return bootstrap_accuracy(kept, draws=draws, seed=seed), len(
            {int(p) for _, p in kept}
        )

    old, old_count = summarize(old_team_correct, want_old=True)
    new, new_count = summarize(new_team_correct, want_old=False)
    return {
        "old_team": old,
        "new_team": new,
        "traded_players_in_old": old_count,
        "traded_players_in_new": new_count,
        "gap": old["accuracy"] - new["accuracy"],
    }
