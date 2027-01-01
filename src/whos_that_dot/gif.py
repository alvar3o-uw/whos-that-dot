"""Render an outcome-blind demo GIF of 90 seconds of one player's movement."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle
from PIL import Image

from . import clips, final, piles, stamp, train

CLEAN = Path("data/clean")
FREEZE_PATH = Path("runs/final-freeze.json")
DEFAULT_OUT = Path("assets/demo.gif")


def select_play(
    games, listed, headline_count, rate, clip_seconds, players_meta, *, game_index=0
):
    """Pick the first valid 10-player play for the highest-ranked top-100 player.

    Selection depends only on (date, game_id), game_index, visibility, running clock,
    and training-time player rank — never on whether the model guessed right.
    """
    length = clip_seconds * rate
    headline = listed[:headline_count]
    ordered = sorted(games, key=lambda item: (item[1], item[0]))
    if not ordered:
        raise ValueError("No last-pile games available for GIF selection")
    if game_index < 0 or game_index >= len(ordered):
        raise ValueError(
            f"game_index {game_index} out of range for {len(ordered)} last-pile games"
        )

    game_id, day, game = ordered[game_index]
    clock = game["clock"]
    period = game["period"]
    ball = game["ball"]
    ball_seen = game["ball_seen"]
    players = game["players"]
    players_seen = game["players_seen"]
    player_ids = game["player_ids"].tolist()

    if len(clock) < length or len(player_ids) < 10:
        raise ValueError(
            f"First last-pile game {game_id} ({day}) has no valid 10-player play"
        )

    # Check the length - 1 transitions inside each length-sample window so index 0 is eligible.
    tick = -np.diff(clock) * rate
    same_period = np.diff(period) == 0
    step_ok = (tick > 0.25) & (tick < 2.25) & same_period
    steps_win = clips.windows(step_ok, length - 1) == (length - 1)

    ball_ok = np.isfinite(ball).all(axis=1) & ball_seen
    ball_win = clips.windows(ball_ok, length) == length
    usable_win = steps_win & ball_win
    if not usable_win.any():
        raise ValueError(
            f"First last-pile game {game_id} ({day}) has no valid 10-player play"
        )

    p_wins = np.empty((len(player_ids), len(usable_win)), dtype=bool)
    for idx in range(len(player_ids)):
        ok = np.isfinite(players[idx]).all(axis=1) & players_seen[idx]
        p_wins[idx] = clips.windows(ok, length) == length

    ten_win = usable_win & (p_wins.sum(axis=0) == 10)
    if not ten_win.any():
        raise ValueError(
            f"First last-pile game {game_id} ({day}) has no valid 10-player play"
        )

    row_by_id = {pid: idx for idx, pid in enumerate(player_ids)}
    for rank_idx, pid in enumerate(headline):
        row = row_by_id.get(pid)
        if row is None:
            continue
        matches = np.flatnonzero(ten_win & p_wins[row])
        if len(matches) == 0:
            continue
        start = int(matches[0])
        end = start + length
        other_rows = [
            idx
            for idx in range(len(player_ids))
            if idx != row and bool(p_wins[idx, start])
        ]
        name = (players_meta.get(str(pid)) or {}).get("name") or str(pid)
        return {
            "game_id": str(game_id),
            "date": str(day),
            "player_id": int(pid),
            "player_name": name,
            "player_rank": rank_idx + 1,
            "start": start,
            "length": length,
            "period": int(period[start]),
            "clock_start": float(clock[start]),
            "clock_end": float(clock[end - 1]),
            "target_xy": players[row, start:end].astype(np.float32),
            "others_xy": players[other_rows, start:end].astype(np.float32),
            "ball_xy": ball[start:end].astype(np.float32),
        }

    raise ValueError(
        f"First last-pile game {game_id} ({day}) has no valid 10-player play for any headline player"
    )


def _extract_90s_sequence(network, game, player_id, headline_count, rules, rate):
    """Extract the exact 10 scored clips (90s) and their cumulative model probabilities."""
    moments, players, starts = clips.cut(
        game, rules, rate, rules["clip_seconds"], use_ball=True
    )
    per_score = rules["clips_per_score"]
    mask = players == player_id
    first_moments = moments[mask][:per_score]
    first_starts = starts[mask][:per_score]
    if len(first_moments) < per_score:
        return None

    with torch.no_grad():
        logits = network(torch.from_numpy(first_moments))[:, :headline_count]
    cum_logits = torch.cumsum(logits, dim=0)
    counts = torch.arange(1, len(first_moments) + 1, dtype=cum_logits.dtype).unsqueeze(
        1
    )
    probs = torch.softmax(cum_logits / torch.sqrt(counts), dim=-1).numpy()
    best_idx = int(cum_logits[-1].argmax().item())

    length = rules["clip_seconds"] * rate
    player_ids = game["player_ids"].tolist()
    row = player_ids.index(player_id)
    p_coords = game["players"]
    b_coords = game["ball"]

    clip_tracks = []
    for clip_idx, start in enumerate(first_starts.tolist()):
        end = start + length
        target_xy = p_coords[row, start:end].astype(np.float32)
        ball_xy = b_coords[start:end].astype(np.float32)
        others_xy = None
        if clip_idx == 0:
            # Find the other on-court players visible in clip 1 for the 10-dot fade intro.
            other_rows = [
                idx
                for idx in range(len(player_ids))
                if idx != row and bool(np.isfinite(p_coords[idx, start:end]).all())
            ][:9]
            if other_rows:
                others_xy = p_coords[other_rows, start:end].astype(np.float32)
        clip_tracks.append(
            {"target_xy": target_xy, "ball_xy": ball_xy, "others_xy": others_xy}
        )
    return clip_tracks, probs, best_idx


def _causal_clip_probs(network, play, headline_count):
    """Fallback single-clip causal probabilities when a game lacks 90s clips."""
    clip = np.concatenate([play["target_xy"], play["ball_xy"]], axis=1)
    length = clip.shape[0]
    prefixes = np.empty((length, length, 4), dtype=np.float32)
    for t in range(length):
        prefix = np.concatenate(
            [clip[: t + 1], np.repeat(clip[t : t + 1], length - t - 1, axis=0)],
            axis=0,
        )
        prefixes[t] = -prefix if prefix[:, 2].mean() < 0 else prefix
    with torch.no_grad():
        logits = network(torch.from_numpy(prefixes))[:, :headline_count]
        probs = torch.softmax(logits, dim=-1).numpy()
    return probs


def _draw_court(ax):
    """Draw a clean broadcast-style NBA court centered at (0, 0) in feet."""
    line = "#38465c"
    paint_fill = "#182132"
    ax.set_facecolor("#111722")
    ax.set_xlim(-49.5, 49.5)
    ax.set_ylim(-27.2, 27.2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.add_patch(Rectangle((-47, -25), 94, 50, fc="#131b29", ec=line, lw=1.4, zorder=0))
    ax.plot([0, 0], [-25, 25], color=line, lw=1.1, zorder=1)
    ax.add_patch(Circle((0, 0), 6, fill=False, ec=line, lw=1.1, zorder=1))
    ax.add_patch(Circle((0, 0), 2, fill=False, ec="#273244", lw=0.9, zorder=1))

    for sign in (-1, 1):
        base = sign * 47.0
        rim_x = sign * 41.75
        key_x = -47.0 if sign == -1 else 28.0
        ax.add_patch(
            Rectangle((key_x, -8), 19, 16, fc=paint_fill, ec=line, lw=1.1, zorder=1)
        )
        ax.add_patch(Circle((sign * 28.0, 0), 6, fill=False, ec=line, lw=1.0, zorder=1))
        ax.plot([sign * 43.0, sign * 43.0], [-3, 3], color="#64748b", lw=1.6, zorder=2)
        ax.add_patch(
            Circle((rim_x, 0), 0.75, fill=False, ec="#f97316", lw=1.4, zorder=2)
        )
        r_t1, r_t2 = (-90, 90) if sign == -1 else (90, 270)
        ax.add_patch(
            Arc(
                (rim_x, 0),
                8.0,
                8.0,
                angle=0,
                theta1=r_t1,
                theta2=r_t2,
                ec="#2b374b",
                lw=0.9,
                zorder=1,
            )
        )
        corner_x = sign * 33.0
        ax.plot([base, corner_x], [22, 22], color=line, lw=1.1, zorder=1)
        ax.plot([base, corner_x], [-22, -22], color=line, lw=1.1, zorder=1)
        theta1, theta2 = (-68, 68) if sign == -1 else (112, 248)
        ax.add_patch(
            Arc(
                (rim_x, 0),
                47.5,
                47.5,
                angle=0,
                theta1=theta1,
                theta2=theta2,
                ec=line,
                lw=1.1,
                zorder=1,
            )
        )


def _resample_clip(arr, n_frames):
    """Linearly resample a clip track along axis -2 to n_frames for smooth 30 fps motion."""
    n = arr.shape[-2]
    if n == n_frames:
        return arr
    src_t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    dst_t = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    flat = arr.reshape(-1, n, arr.shape[-1])
    out = np.empty((flat.shape[0], n_frames, arr.shape[-1]), dtype=np.float32)
    for i in range(flat.shape[0]):
        for d in range(arr.shape[-1]):
            out[i, :, d] = np.interp(dst_t, src_t, flat[i, :, d])
    return out.reshape(*arr.shape[:-2], n_frames, arr.shape[-1])


def _build_timeline(clip_tracks, step_probs, rate, clip_seconds, play):
    """Build 30 fps frame specs syncing the full 90s court motion 1-to-1 with model probs."""
    n_clips = len(clip_tracks)
    total_seconds = n_clips * clip_seconds
    frames = []
    frame_ms = 33  # ~30 fps

    for clip_idx, clip_data in enumerate(clip_tracks):
        # Clip 1 plays at ~3x (90 frames @ 30fps = 3.0s) so the 10-dot fade is silky smooth.
        # Clips 2..10 play at ~6.4x (42 frames @ 30fps = 1.4s/clip) = ~12.6s.
        n_frames = 90 if clip_idx == 0 else 42
        target_xy = _resample_clip(clip_data["target_xy"], n_frames)
        ball_xy = _resample_clip(clip_data["ball_xy"], n_frames)
        others_xy = (
            _resample_clip(clip_data["others_xy"], n_frames)
            if clip_data["others_xy"] is not None
            else None
        )

        prev_probs = step_probs[clip_idx - 1] if clip_idx > 0 else step_probs[0]
        curr_probs = step_probs[min(clip_idx, len(step_probs) - 1)]
        trail_len = 22 if clip_idx == 0 else 12

        for local_i in range(n_frames):
            frac_in_clip = local_i / max(1, n_frames - 1)
            elapsed_s = clip_idx * clip_seconds + frac_in_clip * clip_seconds

            if clip_idx == 0 and local_i < 32:
                other_alpha = 0.88
                phase = "All 10 players + ball"
                isolated = False
                show_bars = False
            elif clip_idx == 0 and local_i < 56:
                fade_frac = (local_i - 32 + 1) / 24.0
                other_alpha = max(0.0, 0.88 * (1.0 - fade_frac))
                phase = "Hiding the other 9 dots..."
                isolated = True
                show_bars = True
            else:
                other_alpha = 0.0
                phase = f"Only 1 dot + ball  (Clip {clip_idx + 1}/{n_clips})"
                isolated = True
                show_bars = True

            if clip_idx == 0:
                probs_now = curr_probs
            else:
                probs_now = (
                    1.0 - frac_in_clip
                ) * prev_probs + frac_in_clip * curr_probs

            trail_start = max(0, local_i - trail_len)
            duration_ms = 1800 if (clip_idx == 0 and local_i == 0) else frame_ms

            frames.append(
                {
                    "target_xy": target_xy[local_i],
                    "trail_xy": target_xy[trail_start : local_i + 1],
                    "ball_xy": ball_xy[local_i],
                    "others_xy": others_xy[:, local_i]
                    if others_xy is not None
                    else None,
                    "other_alpha": other_alpha,
                    "isolated": isolated,
                    "show_bars": show_bars,
                    "phase": phase,
                    "elapsed_s": elapsed_s,
                    "total_s": total_seconds,
                    "probs": probs_now,
                    "is_reveal": False,
                    "duration_ms": duration_ms,
                }
            )

    # Reveal hold frame at the end (3.8s)
    last = dict(frames[-1])
    last["phase"] = "Reveal"
    last["elapsed_s"] = float(total_seconds)
    last["probs"] = step_probs[-1]
    last["is_reveal"] = True
    last["duration_ms"] = 3800
    frames.append(last)
    return frames


def render_gif(
    play,
    clip_tracks,
    step_probs,
    listed,
    players_meta,
    guess_90s_name,
    out_path,
    rate=5,
    clip_seconds=9,
):
    """Render all clips (full 90s sped up) synced 1-to-1 with live top-3 bars."""
    frames = _build_timeline(clip_tracks, step_probs, rate, clip_seconds, play)
    actual_name = play["player_name"]
    headline_count = step_probs.shape[1]
    top_k = min(3, headline_count)

    fig = Figure(figsize=(8.0, 4.0), dpi=100, facecolor="#0b0f17")
    canvas = FigureCanvasAgg(fig)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.52, 1.0], wspace=0.07)
    ax_court = fig.add_subplot(gs[0, 0])
    ax_info = fig.add_subplot(gs[0, 1])

    images = []
    durations = []

    for spec in frames:
        is_reveal = spec["is_reveal"]
        isolated = spec["isolated"]
        ax_court.clear()
        _draw_court(ax_court)

        # Tapered cyan trail inside current clip only (resets cleanly between clips)
        if isolated and len(spec["trail_xy"]) > 1:
            pts = spec["trail_xy"]
            for k in range(len(pts) - 1):
                frac = (k + 1) / (len(pts) - 1)
                ax_court.plot(
                    pts[k : k + 2, 0],
                    pts[k : k + 2, 1],
                    color="#22c55e" if is_reveal else "#38bdf8",
                    alpha=0.14 + 0.55 * frac,
                    lw=1.3 + 1.4 * frac,
                    solid_capstyle="round",
                    zorder=3,
                )

        # Other 9 dots during Clip 1 intro & fade
        if spec["others_xy"] is not None and spec["other_alpha"] > 0.01:
            ax_court.scatter(
                spec["others_xy"][:, 0],
                spec["others_xy"][:, 1],
                s=62,
                c="#cbd5e1",
                alpha=spec["other_alpha"],
                edgecolors="#0b0f17",
                linewidths=0.7,
                zorder=4,
            )

        # Highlight halo + target dot
        dot_color = "#22c55e" if is_reveal else ("#38bdf8" if isolated else "#cbd5e1")
        if isolated:
            ax_court.scatter(
                [spec["target_xy"][0]],
                [spec["target_xy"][1]],
                s=220,
                c=dot_color,
                alpha=0.22,
                edgecolors="none",
                zorder=4,
            )
        ax_court.scatter(
            [spec["target_xy"][0]],
            [spec["target_xy"][1]],
            s=84 if isolated else 62,
            c=dot_color,
            edgecolors="#f8fafc" if isolated else "#0b0f17",
            linewidths=1.1 if isolated else 0.7,
            zorder=5,
        )

        # Ball
        ax_court.scatter(
            [spec["ball_xy"][0]],
            [spec["ball_xy"][1]],
            s=52,
            c="#f97316",
            edgecolors="#ffedd5",
            linewidths=0.8,
            zorder=6,
        )

        ax_court.set_title(
            spec["phase"],
            color="#f1f5f9",
            fontsize=11,
            fontweight="bold",
            pad=8,
            loc="left",
        )
        ax_court.text(
            0.99,
            1.03,
            f"{spec['elapsed_s']:.0f}s / {spec['total_s']}s",
            transform=ax_court.transAxes,
            color="#94a3b8",
            fontsize=9.2,
            fontweight="bold",
            ha="right",
            va="bottom",
        )

        # Right panel
        ax_info.clear()
        ax_info.set_facecolor("#0b0f17")
        ax_info.set_xlim(0, 1)
        ax_info.set_ylim(0, 1)
        ax_info.axis("off")

        ax_info.text(
            0.02,
            0.95,
            "Who's That Dot?",
            color="#f8fafc",
            fontsize=15,
            fontweight="bold",
            va="top",
        )
        ax_info.text(
            0.02,
            0.84,
            f"Game {play['game_id']}  •  {play['date']}",
            color="#64748b",
            fontsize=8.8,
            va="top",
        )

        if spec["show_bars"]:
            probs_now = spec["probs"]
            ax_info.text(
                0.02,
                0.74,
                f"Model's top 3 guesses ({spec['elapsed_s']:.0f}s / {spec['total_s']}s):",
                color="#cbd5e1",
                fontsize=9.3,
                fontweight="bold",
                va="top",
            )
            order = np.argsort(probs_now)[::-1][:top_k]
            for idx, cls_idx in enumerate(order):
                pid = listed[int(cls_idx)]
                name = (players_meta.get(str(pid)) or {}).get("name") or str(pid)
                prob = float(probs_now[cls_idx])
                y = 0.60 - idx * 0.145
                is_actual = name == actual_name
                if is_reveal and is_actual:
                    bar_color = "#22c55e"
                elif idx == 0:
                    bar_color = "#38bdf8"
                else:
                    bar_color = "#334155"

                ax_info.add_patch(
                    FancyBboxPatch(
                        (0.02, y - 0.052),
                        0.94,
                        0.052,
                        boxstyle="round,pad=0.0,rounding_size=0.015",
                        fc="#161f30",
                        ec="none",
                    )
                )
                ax_info.add_patch(
                    FancyBboxPatch(
                        (0.02, y - 0.052),
                        max(0.025, 0.94 * min(prob, 1.0)),
                        0.052,
                        boxstyle="round,pad=0.0,rounding_size=0.015",
                        fc=bar_color,
                        ec="none",
                    )
                )
                ax_info.text(
                    0.02,
                    y + 0.014,
                    f"{idx + 1}. {name}",
                    color="#f8fafc" if idx == 0 else "#cbd5e1",
                    fontsize=9.2,
                    fontweight="bold" if idx == 0 else "normal",
                    va="bottom",
                )
                ax_info.text(
                    0.96,
                    y + 0.014,
                    f"{prob:.0%}",
                    color="#94a3b8",
                    fontsize=8.6,
                    ha="right",
                    va="bottom",
                )
        else:
            ax_info.text(
                0.02,
                0.66,
                "Every player becomes a dot.\nNo name, no number, no team.\n\n"
                "Next: hide 9 players and watch\n90 seconds of just 1 dot +\n"
                "the ball (sped up).",
                color="#94a3b8",
                fontsize=9.5,
                va="top",
                linespacing=1.48,
            )

        if is_reveal:
            matched = guess_90s_name == actual_name
            border = "#22c55e" if matched else "#f59e0b"
            ax_info.add_patch(
                FancyBboxPatch(
                    (0.02, 0.085),
                    0.94,
                    0.165,
                    boxstyle="round,pad=0.0,rounding_size=0.02",
                    fc="#131b29",
                    ec=border,
                    lw=1.2,
                )
            )
            ax_info.text(
                0.055,
                0.20,
                f"Actual: {actual_name}",
                color="#f8fafc",
                fontsize=10.2,
                fontweight="bold",
                va="center",
            )
            if guess_90s_name:
                status = (
                    f"90s guess: {guess_90s_name} (correct)"
                    if matched
                    else f"90s guess: {guess_90s_name}"
                )
                ax_info.text(
                    0.055,
                    0.125,
                    status,
                    color=border,
                    fontsize=8.8,
                    fontweight="bold",
                    va="center",
                )

        ax_info.text(
            0.02,
            0.01,
            "Data: NBA.com  •  Picked blind by rule",
            color="#475569",
            fontsize=7.6,
            va="bottom",
        )

        fig.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.04)
        canvas.draw()
        rgba = np.asarray(canvas.buffer_rgba())
        rgb = Image.fromarray(rgba[:, :, :3], mode="RGB")
        images.append(rgb.quantize(colors=64, method=Image.Quantize.MEDIANCUT))
        durations.append(spec["duration_ms"])

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.name}.{os.getpid()}.tmp")
    images[0].save(
        tmp,
        format="GIF",
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    tmp.replace(out_path)
    return out_path


def _load_model_from_release(release_dir):
    from . import release

    verified = release.verify_checksums(release_dir)
    freeze = json.loads(verified["final-freeze.json"].read_text())
    players_meta = json.loads(verified["players.json"].read_text())
    gif_version = freeze["final_config"]["gif_version"]
    settings_path = verified["settings.toml"]
    rules = release._settings_from_file(settings_path, "train", gif_version)
    cleaning = release._settings_from_file(settings_path, "clean")
    rate = cleaning["moments_per_second"]
    listed = freeze["players"]
    headline_count = freeze["headline_players"]
    network = final.load_weights(
        verified[f"{gif_version}-weights.pt"], rules, rate, len(listed)
    )
    return network, listed, headline_count, players_meta, rules, rate, gif_version


def _load_model_from_freeze():
    if not FREEZE_PATH.exists():
        raise ValueError(
            f"Missing {FREEZE_PATH}; run whos-that-dot score --final first"
        )
    freeze = json.loads(FREEZE_PATH.read_text())
    players_path = CLEAN / "players.json"
    if not players_path.exists():
        raise ValueError(f"Missing {players_path}; run whos-that-dot clean first")
    if stamp.fingerprint(players_path) != freeze["players_json_sha256"]:
        raise ValueError("data/clean/players.json changed after runs/final-freeze.json")
    if stamp.fingerprint(Path("settings.toml")) != freeze["settings_sha256"]:
        raise ValueError("settings.toml changed after runs/final-freeze.json")
    players_meta = json.loads(players_path.read_text())
    gif_version = freeze["final_config"]["gif_version"]
    run_info = freeze["runs"][gif_version]
    run_folder = Path("runs") / run_info["folder"]
    if stamp.fingerprint(run_folder / "weights.pt") != run_info["weights_sha256"]:
        raise ValueError(f"{gif_version} weights changed after runs/final-freeze.json")
    if stamp.fingerprint(run_folder / "stamp.json") != run_info["stamp_sha256"]:
        raise ValueError(f"{gif_version} stamp changed after runs/final-freeze.json")
    network, listed = train.load(run_folder)
    if listed != freeze["players"]:
        raise ValueError(
            f"{gif_version} player list does not match runs/final-freeze.json"
        )
    rules = stamp.settings("train", gif_version)
    cleaning = stamp.settings("clean")
    rate = cleaning["moments_per_second"]
    headline_count = freeze["headline_players"]
    return network, listed, headline_count, players_meta, rules, rate, gif_version


def run(out=DEFAULT_OUT, from_release=None, game_index=0):
    """Select one play blind and render the 90-second animated GIF."""
    clean_verified = stamp.check(CLEAN, "clean")
    if from_release is not None:
        network, listed, headline_count, players_meta, rules, rate, gif_version = (
            _load_model_from_release(Path(from_release))
        )
    else:
        network, listed, headline_count, players_meta, rules, rate, gif_version = (
            _load_model_from_freeze()
        )

    last_games = []
    game_by_id = {}
    for path, game in piles.games(clean_verified.outputs, "last", allow_locked=True):
        gid = path.stem
        day = str(game["date"])
        last_games.append((gid, day, game))
        game_by_id[gid] = game

    play = select_play(
        last_games,
        listed=listed,
        headline_count=headline_count,
        rate=rate,
        clip_seconds=rules["clip_seconds"],
        players_meta=players_meta,
        game_index=game_index,
    )
    seq = _extract_90s_sequence(
        network,
        game_by_id[play["game_id"]],
        play["player_id"],
        headline_count,
        rules,
        rate,
    )
    if seq is not None:
        clip_tracks, step_probs, best_idx = seq
        guess_90s_id = int(listed[best_idx])
    else:
        clip_tracks = [
            {
                "target_xy": play["target_xy"],
                "ball_xy": play["ball_xy"],
                "others_xy": play["others_xy"],
            }
        ]
        step_probs = _causal_clip_probs(network, play, headline_count)[-1:]
        guess_90s_id = int(listed[int(step_probs[-1].argmax())])

    guess_90s_name = (players_meta.get(str(guess_90s_id)) or {}).get("name") or str(
        guess_90s_id
    )
    out_path = render_gif(
        play,
        clip_tracks,
        step_probs,
        listed,
        players_meta,
        guess_90s_name,
        out,
        rate=rate,
        clip_seconds=rules["clip_seconds"],
    )
    final_probs = step_probs[-1]
    top1_idx = int(final_probs.argmax())
    top1_id = int(listed[top1_idx])
    top1_name = (players_meta.get(str(top1_id)) or {}).get("name") or str(top1_id)
    top1_prob = float(final_probs[top1_idx])
    size_kb = out_path.stat().st_size / 1024
    print(
        f"Saved {out_path} ({size_kb:.0f} KB) from {gif_version}: "
        f"game {play['game_id']} ({play['date']}), actual {play['player_name']}, "
        f"90s guess {guess_90s_name} ({top1_prob:.0%})"
    )
    return {
        "out": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "gif_version": gif_version,
        "game_id": play["game_id"],
        "date": play["date"],
        "player_id": play["player_id"],
        "player_name": play["player_name"],
        "clip_guess": top1_name,
        "clip_prob": top1_prob,
        "guess_90s": guess_90s_name,
    }
