"""Score the finished version 1 networks on 2026-27 games, with no retraining.

The rule, fixed before any score was seen: the networks still know how a player
moves only if the whole 95% range of their lead over the scrambled network is
above zero.
"""

import json
import tomllib
from pathlib import Path

import numpy as np

from . import clean, clips, final, final_eval, piles, runs, score, season, stamp

CHECK_PATH = Path("runs/season-check.json")
REPORT_PATH = Path("runs/season-report.json")
# The Release changed these after version 1 was locked; neither affects a score.
CHANGED_SINCE = ("__init__.py", "final.py")
CHECK_FIRST = "Run whos-that-dot score-season --check"


def _version_1():
    """Load version 1's networks and report once its locked files still match."""
    if not final.FREEZE_PATH.exists() or not final.FINAL_REPORT_PATH.exists():
        raise ValueError("No final report found. Run whos-that-dot score --final")
    frozen = json.loads(final.FREEZE_PATH.read_text())
    report = json.loads(final.FINAL_REPORT_PATH.read_text())
    config = stamp.settings("final")
    names = [*config["versions"], config["no_ball"], config["scrambled"]]
    found = {name: runs.find(name) for name in names}
    folder, verified = found[names[0]]
    roles = {
        player: record.get("role")
        for player, record in json.loads(
            (clean.CLEAN / "players.json").read_text()
        ).items()
    }
    now = final._build_manifest(
        found,
        config,
        json.loads((folder / "run.json").read_text())["players"],
        report["headline_players"],
        roles,
        json.loads((clean.CLEAN / "traded.json").read_text()),
    )
    for manifest in (now, frozen):
        for name in CHANGED_SINCE:
            manifest["code"].pop(name, None)
    if now != frozen or report["freeze_sha256"] != stamp.fingerprint(final.FREEZE_PATH):
        raise ValueError("Version 1's files changed since its final scoring")
    return {
        "config": config,
        "folders": {name: run[0] for name, run in found.items()},
        "rules": verified.settings,
        "rate": verified.parent.settings["moments_per_second"],
        "listed": now["players"],
        "first": now["headline_players"],
        "report": report,
    }


def _cleaned(folder):
    """Return a folder's cleaned games once they match the code and settings."""
    path = folder / "report.json"
    if not path.exists():
        raise ValueError(f"No {path} found. Run whos-that-dot clean-season")
    report = json.loads(path.read_text())
    used = report["settings"]
    settings = tomllib.loads(Path("season.toml").read_text())["season"]
    cleaning = stamp.settings("clean")
    package = Path(__file__).parent
    if (
        used["season"] != json.loads(json.dumps(settings, default=str))
        or any(cleaning[key] != value for key, value in used["clean"].items())
        or any(
            stamp.fingerprint(package / name) != digest
            for name, digest in report["code"].items()
        )
        or any(
            not Path(name).exists() or stamp.fingerprint(Path(name)) != digest
            for name, digest in report["outputs"].items()
        )
    ):
        raise ValueError(
            f"{folder} or its code changed. Run whos-that-dot clean-season"
        )
    return report


def _inputs(folder):
    """Fingerprint everything a saved result depends on."""
    return {
        "season_settings": stamp.fingerprint(Path("season.toml")),
        "code": {
            path.name: stamp.fingerprint(path)
            for path in (Path(__file__), Path(final.__file__))
        },
        "version_1": {
            path.name: stamp.fingerprint(path)
            for path in (final.FREEZE_PATH, final.FINAL_REPORT_PATH)
        },
        "games": stamp.fingerprint(folder / "report.json"),
    }


def _predict(version_1, cleaned):
    """Guess every player-game with the three main networks.

    Returns the clips, who each player-game shows, its game and the clip scores.
    """
    rules, listed = version_1["rules"], version_1["listed"]
    moments, _, real, games = final._collect(
        piles.games_by_ids(cleaned["outputs"], cleaned["saved"]),
        listed,
        rules,
        version_1["rate"],
    )
    if moments is None or not (real < version_1["first"]).any():
        raise ValueError("No headline player has enough clips in these games")
    size = len(real), rules["clips_per_score"], len(listed)
    main = [
        final._predict(version_1["folders"][name], moments, *size)
        for name in version_1["config"]["versions"]
    ]
    return moments, real, games, size, main


def _correct(version_1, guesses, real, games):
    """Mark each player-game right or wrong, on the first players and on all."""
    return final_eval.headline_and_full(
        guesses, real, games, version_1["listed"], first_players=version_1["first"]
    )


def _check(version_1):
    """Score last April's games as read from the new files and save the result."""
    marks = tomllib.loads(Path("season.toml").read_text())["check"]
    cleaned = _cleaned(season.CHECK)
    _, real, games, _, main = _predict(version_1, cleaned)
    starts = [_correct(version_1, guesses, real, games)[0] for guesses in main]
    summary = final_eval.multi_start_summary(starts)
    wanted = {
        (guess["game"], guess["player"])
        for guess in version_1["report"]["primary_guesses"]
        if guess["first"] is not None
    }
    share = len(wanted & set(starts[0])) / len(wanted)
    expected = version_1["report"]["headline"]["mean"]
    gap = summary["mean"] - expected
    passed = (
        abs(gap) <= marks["largest_gap"] + 1e-9
        and share >= marks["smallest_share"] - 1e-9
    )
    final._write_json(
        CHECK_PATH,
        {
            "passed": passed,
            "score": summary,
            "expected": expected,
            "gap": gap,
            "share_found": share,
            "inputs": _inputs(season.CHECK),
        },
    )
    line = (
        f"last April scores {summary['mean']:.1%} from the new files, "
        f"{expected:.1%} before, with {share:.1%} of the same player-games"
    )
    if not passed:
        raise ValueError(f"Check failed: {line}")
    print(f"Check passed: {line}")


def _passing_check():
    """Refuse unless the check passed with today's code, settings and games."""
    if not CHECK_PATH.exists():
        raise ValueError(f"No check found. {CHECK_FIRST}")
    check = json.loads(CHECK_PATH.read_text())
    if check["passed"] is not True:
        raise ValueError(f"The last check failed. Fix it first. {CHECK_FIRST}")
    _cleaned(season.CHECK)
    if check["inputs"] != _inputs(season.CHECK):
        raise ValueError(f"Something changed since the check. {CHECK_FIRST}")


def _last_teams():
    """Name each player's team in his latest game of last season."""
    latest = {}
    report = json.loads((clean.CLEAN / "report.json").read_text())
    for pile in piles.NAMES:
        for number in report[pile]["saved"]:
            with np.load(clean.CLEAN / f"{number}.npz") as game:
                day, played = str(game["date"]), game["appeared"]
                for player, team in zip(
                    game["player_ids"][played].tolist(),
                    game["team_ids"][played].tolist(),
                    strict=True,
                ):
                    latest[player] = max(latest.get(player, ("", 0)), (day, team))
    return {player: team for player, (_, team) in latest.items()}


def _days_and_teams(numbers):
    """Return each game's date and its players' teams."""
    found = {}
    for number in numbers:
        with np.load(season.SEASON / f"{number}.npz") as game:
            teams = zip(
                game["player_ids"].tolist(), game["team_ids"].tolist(), strict=True
            )
            found[number] = str(game["date"]), dict(teams)
    return found


def _part(correct, keys):
    """Score the main networks on some of the player-games."""
    kept = {key: correct[key] for key in keys}
    return final_eval.bootstrap_accuracy(kept) if kept else {"player_games": 0}


def _evaluate(version_1):
    """Compare the main networks with both rivals on this season's games."""
    config, folders = version_1["config"], version_1["folders"]
    listed, first = version_1["listed"], version_1["first"]
    moments, real, games, size, main = _predict(version_1, _cleaned(season.SEASON))
    guesses = {
        # The same seed version 1's scrambled test used.
        "scrambled": final._predict(
            folders[config["scrambled"]], clips.scramble(moments, seed=42), *size
        ),
        "spots_only": final._rival_scores(
            folders[config["versions"][0]], moments, config["square_feet"], *size
        ),
    }
    starts = [_correct(version_1, scores, real, games) for scores in main]
    rivals = {
        name: _correct(version_1, scores, real, games)
        for name, scores in guesses.items()
    }
    results = {}
    for i, name in enumerate(("headline", "whole_list")):
        average = final._average_correct([start[i] for start in starts])
        results[name] = {
            "main": final_eval.multi_start_summary([start[i] for start in starts]),
            "lead": final_eval.bootstrap_diff(average, rivals["scrambled"][i]),
            **{
                rival: final_eval.bootstrap_accuracy(correct[i])
                for rival, correct in rivals.items()
            },
        }

    average = final._average_correct([start[0] for start in starts])
    before, now = _last_teams(), _days_and_teams(sorted(set(games)))
    moved = {
        (game, listed[place]): now[game][1][listed[place]] != before[listed[place]]
        for game, place in zip(games, real.tolist(), strict=True)
    }
    months = {}
    for key in average:
        months.setdefault(now[key[0]][0][:7], []).append(key)
    named = {
        name: {
            "main": [score.named(scores[:, :, :count], listed) for scores in main],
            **{
                rival: score.named(scores[:, :, :count], listed)
                for rival, scores in guesses.items()
            },
        }
        for name, count in (("first", first), ("all", len(listed)))
    }

    def guessed(name, row):
        return {
            "main": [start[row] for start in named[name]["main"]],
            **{rival: named[name][rival][row] for rival in guesses},
        }

    last_april = version_1["report"]["headline"]
    return {
        "still_knows": results["headline"]["lead"]["low"] > 0,
        "seconds": version_1["report"]["seconds"],
        "headline_players": first,
        "total_players": len(listed),
        **results,
        "last_april": {key: last_april[key] for key in ("mean", "low", "high")},
        "drop": last_april["mean"] - results["headline"]["main"]["mean"],
        "splits": {
            "team": {
                "same": _part(average, [key for key in average if not moved[key]]),
                "new": _part(average, [key for key in average if moved[key]]),
            },
            "month": {month: _part(average, months[month]) for month in sorted(months)},
        },
        "guesses": [
            {
                "game": game,
                "date": now[game][0],
                "player": listed[place],
                "new_team": moved[game, listed[place]],
                "first": guessed("first", row) if place < first else None,
                "all": guessed("all", row),
            }
            for row, (game, place) in enumerate(zip(games, real.tolist(), strict=True))
        ],
    }


def _print(report):
    def shown(result, key="accuracy", style=".1%"):
        return (
            f"{result[key]:{style}} "
            f"(95% range {result['low']:{style}} to {result['high']:{style}})"
        )

    for name, count in (
        ("headline", report["headline_players"]),
        ("whole_list", report["total_players"]),
    ):
        result = report[name]
        label = "First" if name == "headline" else "All"
        main = result["main"]
        print(
            f"{label} {count} players, {main['player_games']} player-games in "
            f"{main['games']} games: {shown(main, 'mean')}"
        )
        print(f"  Scrambled network: {shown(result['scrambled'])}")
        print(f"  Lead over it: {shown(result['lead'], 'points', '+.1%')}")
        print(f"  Spots only: {shown(result['spots_only'])}")
    print(
        f"Last April: {shown(report['last_april'], 'mean')}, "
        f"change since {-report['drop']:+.1%}"
    )
    for split in report["splits"].values():
        for name, part in split.items():
            value = shown(part) if part["player_games"] else "no player-games"
            print(f"  {name}: {value}, {part['player_games']} player-games")
    verdict = (
        "it still knows how they move"
        if report["still_knows"]
        else "it doesn't still know how they move"
    )
    print(f"Verdict: {verdict}")


def run(check=False):
    if check:
        _check(_version_1())
        return
    # Cheap refusals first: nothing is scored without a passing check.
    saved = None
    if REPORT_PATH.exists():
        saved = json.loads(REPORT_PATH.read_text())
    elif not CHECK_PATH.exists():
        raise ValueError(f"No check found. {CHECK_FIRST}")
    version_1 = _version_1()
    _passing_check()
    _cleaned(season.SEASON)
    inputs = _inputs(season.SEASON) | {"check": stamp.fingerprint(CHECK_PATH)}
    if saved:
        if saved["inputs"] != inputs:
            raise ValueError(f"Something changed since {REPORT_PATH} was written")
        print(f"Loaded saved report from {REPORT_PATH}")
    else:
        saved = _evaluate(version_1) | {"inputs": inputs}
        final._create_freeze_exclusive(REPORT_PATH, saved)
    _print(saved)
