"""Freeze rules and run the five final honesty tests (or rehearse on middle)."""

import json
from pathlib import Path

import numpy as np
import torch

from . import (
    accuracy,
    clips,
    final_eval,
    piles,
    places,
    runs,
    score,
    stamp,
    train,
)

FREEZE_PATH = Path("runs/final-freeze.json")
FINAL_REPORT_PATH = Path("runs/final-report.json")
REHEARSAL_REPORT_PATH = Path("runs/rehearsal-report.json")
CODE_MODULES = (
    accuracy,
    clips,
    final_eval,
    piles,
    places,
    runs,
    score,
    stamp,
    train,
)


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def _collect(game_iter, listed, rules, rate, *, use_ball=True):
    per_score = rules["clips_per_score"]
    chosen, real, numbers = [], [], []
    for path, game in game_iter:
        moments, players, _ = clips.cut(
            game, rules, rate, rules["clip_seconds"], use_ball=use_ball
        )
        for place, player in enumerate(listed):
            first = moments[players == player][:per_score]
            if len(first) == per_score:
                chosen.append(first)
                real.append(place)
                numbers.append(path.stem)
    if not chosen:
        return None, np.array([], dtype=np.int64), []
    return np.concatenate(chosen), np.array(real, dtype=np.int64), numbers


def _predict(folder, moments, count, per_score, num_players):
    network, _ = train.load(folder)
    with torch.no_grad():
        parts = [network(part) for part in torch.from_numpy(moments).split(2048)]
    return torch.cat(parts).numpy().reshape(count, per_score, num_players)


def _rival_scores(folder, moments, feet, count, per_score, num_players):
    with np.load(folder / "places.npz") as saved:
        table = saved[str(feet)]
    return places.scores(moments, table, feet).reshape(count, per_score, num_players)


def _average_correct(per_start):
    shared = set(per_start[0])
    for item in per_start[1:]:
        shared.intersection_update(item)
    return {
        key: sum(item[key] for item in per_start) / len(per_start) for key in shared
    }


def _build_manifest(found, cfg, listed, first_players, roles, traded):
    clean_parent = next(iter(found.values()))[1].parent
    code_files = [Path(__file__), *(Path(mod.__file__) for mod in CODE_MODULES)]
    return {
        "settings_sha256": stamp.fingerprint(Path("settings.toml")),
        "code": {str(path): stamp.fingerprint(path) for path in code_files},
        "clean_stamp_sha256": clean_parent.digest,
        "players_json_sha256": stamp.fingerprint(Path("data/clean/players.json")),
        "traded_json_sha256": stamp.fingerprint(Path("data/clean/traded.json")),
        "final_config": cfg,
        "runs": {
            version: {
                "folder": folder.name,
                "stamp_sha256": verified.digest,
                "weights_sha256": stamp.fingerprint(folder / "weights.pt"),
            }
            for version, (folder, verified) in found.items()
        },
        "players": listed,
        "headline_players": first_players,
        "roles": {str(p): roles.get(str(p)) for p in listed[:first_players]},
        "traded_players": sorted(int(p) for p in traded["players"]),
        "old_team_games": sorted(traded["games"]),
    }


def _print_summary(report, *, label):
    head = report["headline"]
    whole = report["whole_list"]
    rival = report["spots_only"]
    tests = report["tests"]
    print(f"{label} ({report['pile']} pile, {report['seconds']} s per player-game)")
    print(
        f"First {report['headline_players']} players ({head['player_games']} player-games, "
        f"{head['games']} games): 3-start mean {head['mean']:.1%} "
        f"(95% range {head['low']:.1%} to {head['high']:.1%}, spread {head['spread']:.1%}), "
        f"spots-only ({report['square_feet']} ft) {rival['headline']['accuracy']:.1%}"
    )
    print(
        f"All {report['total_players']} players ({whole['player_games']} player-games): "
        f"3-start mean {whole['mean']:.1%} "
        f"(95% range {whole['low']:.1%} to {whole['high']:.1%}, spread {whole['spread']:.1%}), "
        f"spots-only {rival['whole_list']['accuracy']:.1%}"
    )
    sc = tests["scrambled"]
    print(
        f"Test 1 (scrambled): main on scrambled {sc['main_on_scrambled']['headline']['accuracy']:.1%}, "
        f"scrambled-trained {sc['scrambled_net_on_scrambled']['headline']['accuracy']:.1%}"
    )
    ct = tests["changed_teams"]
    if "skipped" in ct:
        print(f"Test 2 (changed teams): skipped ({ct['skipped']})")
    else:
        print(
            f"Test 2 (changed teams, full list): old-team {ct['old_team']['accuracy']:.1%} "
            f"({ct['old_team']['player_games']} pg, {ct['traded_players_in_old']} players) vs "
            f"new-team {ct['new_team']['accuracy']:.1%} "
            f"({ct['new_team']['player_games']} pg, {ct['traded_players_in_new']} players)"
        )
    sr = tests["same_role"]
    print(
        f"Test 3 (same role only): {sr['overall']['accuracy']:.1%} "
        f"({sr['eligible_players']} ranked, {sr['unranked_players']} unranked)"
    )
    nb = tests["no_ball"]
    print(
        f"Test 4 (remove the ball): no-ball {nb['headline']['accuracy']:.1%} "
        f"(vs main start {nb['diff_headline']['points']:+.1%})"
    )
    if report.get("playoffs"):
        po = report["playoffs"]
        print(
            f"Playoffs: first {report['headline_players']} "
            f"{po['headline']['mean']:.1%} (95% range {po['headline']['low']:.1%} to "
            f"{po['headline']['high']:.1%}), rival {po['spots_only']['headline']['accuracy']:.1%}"
        )


def run(rehearse=False):
    section = "rehearse" if rehearse else "final"
    cfg = stamp.settings(section)
    main_versions = list(cfg["versions"])
    no_ball_version = cfg["no_ball"]
    scrambled_version = cfg["scrambled"]
    all_versions = [*main_versions, no_ball_version, scrambled_version]

    found = {version: runs.find(version) for version in all_versions}
    first_folder, first_verified = found[main_versions[0]]
    clean_parent = first_verified.parent
    rules = first_verified.settings
    cleaning = clean_parent.settings
    rate = cleaning["moments_per_second"]
    per_score = rules["clips_per_score"]
    feet = cfg["square_feet"]
    if feet not in rules["square_feet"]:
        raise ValueError(f"Frozen square_feet {feet} not in train.square_feet")

    listed = json.loads((first_folder / "run.json").read_text())["players"]
    for version, (folder, verified) in found.items():
        if verified.parent.digest != clean_parent.digest:
            raise ValueError(f"{version} used a different clean stamp")
        other_list = json.loads((folder / "run.json").read_text())["players"]
        if other_list != listed:
            raise ValueError(
                f"{version} has a different player list than {main_versions[0]}"
            )
        if (
            verified.settings["clip_seconds"] != rules["clip_seconds"]
            or verified.settings["clips_per_score"] != per_score
            or verified.settings["headline_players"] != rules["headline_players"]
        ):
            raise ValueError(f"{version} has mismatched scoring settings")

    players_file = Path("data/clean/players.json")
    traded_file = Path("data/clean/traded.json")
    for required in (players_file, traded_file):
        if str(required) not in clean_parent.outputs:
            raise ValueError(
                f"{required} missing from clean stamp. Run whos-that-dot clean"
            )

    players_meta = json.loads(players_file.read_text())
    roles_by_player = {pid: info.get("role") for pid, info in players_meta.items()}
    traded = json.loads(traded_file.read_text())
    first_players = min(rules["headline_players"], len(listed))

    freeze_sha = None
    if not rehearse:
        manifest = _build_manifest(
            found, cfg, listed, first_players, roles_by_player, traded
        )
        if FREEZE_PATH.exists():
            frozen = json.loads(FREEZE_PATH.read_text())
            if frozen != manifest:
                raise ValueError(
                    "Frozen inputs or code changed after runs/final-freeze.json was written"
                )
            if not FINAL_REPORT_PATH.exists():
                raise ValueError(
                    "Partial final run: runs/final-freeze.json exists without runs/final-report.json"
                )
            saved = json.loads(FINAL_REPORT_PATH.read_text())
            if saved.get("freeze_sha256") != stamp.fingerprint(FREEZE_PATH):
                raise ValueError(
                    "runs/final-report.json does not match runs/final-freeze.json"
                )
            print("Loaded saved report from runs/final-report.json")
            _print_summary(saved, label="Final")
            return
        _write_json(FREEZE_PATH, manifest)
        freeze_sha = stamp.fingerprint(FREEZE_PATH)

    pile = "middle" if rehearse else "last"
    allow_locked = not rehearse
    moments_ball, real_ball, games_ball = _collect(
        piles.games(clean_parent.outputs, pile, allow_locked=allow_locked),
        listed,
        rules,
        rate,
        use_ball=True,
    )
    if moments_ball is None or not (real_ball < first_players).any():
        raise ValueError(f"No headline player has enough clips in the {pile} pile")

    main_preds = [
        _predict(found[v][0], moments_ball, len(real_ball), per_score, len(listed))
        for v in main_versions
    ]
    main_hf = [
        final_eval.headline_and_full(
            preds, real_ball, games_ball, listed, first_players=first_players
        )
        for preds in main_preds
    ]
    headline_summary = final_eval.multi_start_summary([h for h, _ in main_hf])
    whole_summary = final_eval.multi_start_summary([f for _, f in main_hf])

    rival_preds = _rival_scores(
        first_folder, moments_ball, feet, len(real_ball), per_score, len(listed)
    )
    rival_h, rival_f = final_eval.headline_and_full(
        rival_preds, real_ball, games_ball, listed, first_players=first_players
    )
    spots_only = {
        "headline": final_eval.bootstrap_accuracy(rival_h),
        "whole_list": final_eval.bootstrap_accuracy(rival_f),
    }

    # Test 1: scrambled movement (main start 1 + scrambled-trained network)
    scrambled_moments = clips.scramble(moments_ball, seed=42)
    main_scr_preds = _predict(
        first_folder, scrambled_moments, len(real_ball), per_score, len(listed)
    )
    main_scr_h, main_scr_f = final_eval.headline_and_full(
        main_scr_preds, real_ball, games_ball, listed, first_players=first_players
    )
    scr_net_preds = _predict(
        found[scrambled_version][0],
        scrambled_moments,
        len(real_ball),
        per_score,
        len(listed),
    )
    scr_net_h, scr_net_f = final_eval.headline_and_full(
        scr_net_preds, real_ball, games_ball, listed, first_players=first_players
    )
    primary_h, primary_f = main_hf[0]
    scrambled_test = {
        "main_on_scrambled": {
            "headline": final_eval.bootstrap_accuracy(main_scr_h),
            "whole_list": final_eval.bootstrap_accuracy(main_scr_f),
            "diff_headline": final_eval.bootstrap_diff(main_scr_h, primary_h),
            "diff_whole_list": final_eval.bootstrap_diff(main_scr_f, primary_f),
        },
        "scrambled_net_on_scrambled": {
            "headline": final_eval.bootstrap_accuracy(scr_net_h),
            "whole_list": final_eval.bootstrap_accuracy(scr_net_f),
            "diff_headline": final_eval.bootstrap_diff(scr_net_h, primary_h),
            "diff_whole_list": final_eval.bootstrap_diff(scr_net_f, primary_f),
        },
    }

    # Test 2: changed teams (full list, 3-start average on old-team vs new-team)
    old_moments, old_real, old_games = _collect(
        piles.games_by_ids(clean_parent.outputs, traded["games"]),
        listed,
        rules,
        rate,
        use_ball=True,
    )
    if old_moments is not None and traded["players"]:
        old_full_starts = [
            final_eval.headline_and_full(
                _predict(
                    found[v][0], old_moments, len(old_real), per_score, len(listed)
                ),
                old_real,
                old_games,
                listed,
                first_players=first_players,
            )[1]
            for v in main_versions
        ]
        try:
            changed_teams_test = final_eval.changed_teams(
                _average_correct(old_full_starts),
                _average_correct([f for _, f in main_hf]),
                traded["players"],
            )
        except ValueError as err:
            changed_teams_test = {"skipped": str(err)}
    else:
        changed_teams_test = {"skipped": "no traded player examples"}

    # Test 3: same role only (top-100, primary start)
    same_role_test = final_eval.same_role_only(
        main_preds[0],
        real_ball,
        games_ball,
        listed,
        roles_by_player,
        first_players=first_players,
    )

    # Test 4: remove the ball (no-ball network vs primary start on shared examples)
    moments_nb, real_nb, games_nb = _collect(
        piles.games(clean_parent.outputs, pile, allow_locked=allow_locked),
        listed,
        rules,
        rate,
        use_ball=False,
    )
    nb_preds = _predict(
        found[no_ball_version][0], moments_nb, len(real_nb), per_score, len(listed)
    )
    nb_h, nb_f = final_eval.headline_and_full(
        nb_preds, real_nb, games_nb, listed, first_players=first_players
    )
    no_ball_test = {
        "headline": final_eval.bootstrap_accuracy(nb_h),
        "whole_list": final_eval.bootstrap_accuracy(nb_f),
        "diff_headline": final_eval.bootstrap_diff(nb_h, primary_h),
        "diff_whole_list": final_eval.bootstrap_diff(nb_f, primary_f),
    }

    # Playoffs (final mode only)
    playoffs_report = None
    if not rehearse:
        po_moments, po_real, po_games = _collect(
            piles.games(clean_parent.outputs, "playoffs", allow_locked=True),
            listed,
            rules,
            rate,
            use_ball=True,
        )
        if po_moments is not None and (po_real < first_players).any():
            po_hf = [
                final_eval.headline_and_full(
                    _predict(
                        found[v][0], po_moments, len(po_real), per_score, len(listed)
                    ),
                    po_real,
                    po_games,
                    listed,
                    first_players=first_players,
                )
                for v in main_versions
            ]
            po_rival = _rival_scores(
                first_folder, po_moments, feet, len(po_real), per_score, len(listed)
            )
            po_rh, po_rf = final_eval.headline_and_full(
                po_rival, po_real, po_games, listed, first_players=first_players
            )
            playoffs_report = {
                "headline": final_eval.multi_start_summary([h for h, _ in po_hf]),
                "whole_list": final_eval.multi_start_summary([f for _, f in po_hf]),
                "spots_only": {
                    "headline": final_eval.bootstrap_accuracy(po_rh),
                    "whole_list": final_eval.bootstrap_accuracy(po_rf),
                },
            }

    first_guesses = score.named(main_preds[0][:, :, :first_players], listed)
    all_guesses = score.named(main_preds[0], listed)
    report = {
        "pile": pile,
        "seconds": per_score * rules["clip_seconds"],
        "headline_players": first_players,
        "total_players": len(listed),
        "square_feet": feet,
        "versions": {
            "main": main_versions,
            "no_ball": no_ball_version,
            "scrambled": scrambled_version,
            "gif": cfg["gif_version"],
        },
        "headline": headline_summary,
        "whole_list": whole_summary,
        "spots_only": spots_only,
        "tests": {
            "scrambled": scrambled_test,
            "changed_teams": changed_teams_test,
            "same_role": same_role_test,
            "no_ball": no_ball_test,
        },
        "playoffs": playoffs_report,
        "primary_guesses": [
            {
                "game": game_id,
                "player": listed[place],
                "first": first if place < first_players else None,
                "all": of_all,
            }
            for game_id, place, first, of_all in zip(
                games_ball, real_ball.tolist(), first_guesses, all_guesses, strict=True
            )
        ],
    }
    if freeze_sha is not None:
        report["freeze_sha256"] = freeze_sha

    target = REHEARSAL_REPORT_PATH if rehearse else FINAL_REPORT_PATH
    _write_json(target, report)
    _print_summary(report, label="Rehearsal" if rehearse else "Final")
