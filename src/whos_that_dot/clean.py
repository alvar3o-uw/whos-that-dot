import gzip
import json
import math
import re
import zlib
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from itertools import repeat
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from . import stamp

RAW = Path("data/raw")
ZIP = RAW / "archive.zip"
CLEAN = Path("data/clean")
GAME = re.compile(
    r"NBA-2025-26-all-Tracking/games/([0-9]{4}-[0-9]{2}-[0-9]{2})/(002[0-9]{7})/tracking\.jsonl\.gz"
)


def choose(config):
    games = []
    with ZipFile(ZIP) as archive:
        for entry in archive.infolist():
            match = GAME.fullmatch(entry.orig_filename)
            if match:
                day, number = match.groups()
                try:
                    games.append((date.fromisoformat(day), number, entry))
                except ValueError:
                    continue
    games.sort(key=lambda game: game[:2])
    for name in ("training", "middle"):
        first, last = config[name + "_first"], config[name + "_last"]
        count = config[name + "_games"]
        if not isinstance(count, int) or count < 1 or first > last:
            raise ValueError(f"Invalid {name} range or game count")
        candidates = [game for game in games if first <= game[0] <= last]
        if count < len(candidates):
            end = len(candidates) - 1
            intervals = max(1, count - 1)
            # Nearest index, taking the earlier game on an exact tie.
            candidates = [
                candidates[math.ceil(i * end / intervals - 0.5)] for i in range(count)
            ]
        yield name, candidates


def position(item):
    if item and item.get("xyz"):
        x, y = item["xyz"][:2]
        if x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
            return x, y


def read_periods(stream, number, rate):
    periods = {}
    remaining = 300_000_000
    while line := stream.readline(remaining + 1):
        remaining -= len(line)
        if remaining < 0:
            raise ValueError("tracking exceeds 300 MB")
        row = json.loads(line)
        if row["phase"] != "period":
            continue
        if str(row["game_id"]).zfill(10) != number:
            raise ValueError("wrong game id")
        period = int(row["period"])
        timestamp = row["timestamp_ms"]
        start, slots = periods.setdefault(period, (timestamp, {}))
        elapsed = timestamp - start
        if not 0 <= elapsed <= 10_800_000:
            raise ValueError("invalid period duration")
        slot = round(elapsed * rate / 1000)
        players = {}
        for side in ("home_players", "away_players"):
            for player in row[side]:
                if player["on_court"] is True:
                    players[int(player["player_id"])] = (
                        int(player["team_id"]),
                        position(player),
                    )
        slots[slot] = row["game_clock_ms"], position(row["ball"]), players
    if not periods:
        raise ValueError("no period rows")
    return periods


def interpolate(values, period, steps):
    import numpy as np

    seen = np.isfinite(values[:, 0])
    indices = np.flatnonzero(seen)
    gaps = np.diff(indices)
    for k in np.flatnonzero((gaps > 1) & (gaps <= steps)):
        left, right = indices[k : k + 2]
        if period[left] == period[right]:
            values[left : right + 1] = np.linspace(
                values[left], values[right], right - left + 1
            )
    return seen


def arrays(periods, steps):
    import numpy as np

    teams = {}
    length = 0
    for _, slots in periods.values():
        length += max(slots) + 1
        for _, _, lineup in slots.values():
            for player, (team, _) in lineup.items():
                teams[player] = team
    if not teams:
        raise ValueError("no on-court players")
    index = {player: i for i, player in enumerate(sorted(teams))}
    period = np.empty(length, dtype=np.int32)
    clock = np.full(length, np.nan, dtype=np.float32)
    ball = np.full((length, 2), np.nan, dtype=np.float32)
    players = np.full((len(index), length, 2), np.nan, dtype=np.float32)
    offset = 0
    for p, (_, slots) in periods.items():
        size = max(slots) + 1
        period[offset : offset + size] = p
        for slot, (ms, xy, lineup) in slots.items():
            t = offset + slot
            if ms is not None and math.isfinite(ms):
                clock[t] = ms / 1000
            if xy:
                ball[t] = xy
            for player, (_, coords) in lineup.items():
                if coords:
                    players[index[player], t] = coords
        offset += size
    interpolate(clock[:, None], period, steps)
    return {
        "period": period,
        "clock": clock,
        "ball": ball,
        "ball_seen": interpolate(ball, period, steps),
        "player_ids": list(index),
        "team_ids": [teams[i] for i in index],
        "players": players,
        "players_seen": np.stack(
            [interpolate(track, period, steps) for track in players]
        ),
    }


def save(game, config):
    import numpy as np

    day, number, entry = game
    rate = config["moments_per_second"]
    try:
        if entry.compress_size > 50_000_000:
            raise ValueError("packed size exceeds 50 MB")
        with (
            ZipFile(ZIP) as archive,
            archive.open(entry) as packed,
            gzip.open(packed) as stream,
        ):
            periods = read_periods(stream, number, rate)
        data = arrays(periods, math.floor(rate * config["longest_gap_seconds"]))
    except (
        BadZipFile,
        OSError,
        EOFError,
        zlib.error,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        RuntimeError,
    ) as error:
        return " ".join(str(error).splitlines())[:120] or "invalid tracking"
    path = CLEAN / f"{number}.npz"
    temp = path.with_suffix(".npz.tmp")
    with temp.open("wb") as file:
        np.savez(file, game_id=number, date=day.isoformat(), **data)
    temp.replace(path)


def run():
    snapshot = stamp.start(
        "clean", [Path(__file__), Path(stamp.__file__)], (RAW, "download")
    )
    config = snapshot["settings"]
    rate = config["moments_per_second"]
    if (
        not isinstance(rate, int)
        or rate <= 0
        or not 0 <= config["longest_gap_seconds"] < float("inf")
    ):
        raise ValueError("Invalid clean sampling rate or gap")
    if (
        config["training_first"] <= config["middle_last"]
        and config["middle_first"] <= config["training_last"]
    ):
        raise ValueError("Training and middle dates overlap")
    try:
        ranges = dict(choose(config))
    except BadZipFile:
        raise ValueError("Invalid archive.zip") from None
    games = [game for group in ranges.values() for game in group]
    chosen = {number for _, number, _ in games}
    if len(chosen) != len(games):
        raise ValueError("Duplicate game ID selected")
    CLEAN.mkdir(parents=True, exist_ok=True)
    (CLEAN / "stamp.json").unlink(missing_ok=True)
    for path in CLEAN.glob("*.npz"):
        if path.stem not in chosen and path.is_file():
            path.unlink()
    outputs = []
    summary = []
    skipped = []
    empty = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = pool.map(save, games, repeat(config))
        for name, group in ranges.items():
            before = len(outputs)
            for (_, number, _), error in zip(group, results):
                path = CLEAN / f"{number}.npz"
                if error:
                    path.unlink(missing_ok=True)
                    skipped.append(f"{number}: {error}")
                else:
                    outputs.append(path)
            saved = len(outputs) - before
            requested = config[name + "_games"]
            summary.append(
                f"{name}: {saved} saved of {requested} requested ({len(group)} selected)"
            )
            if not saved:
                empty.append(name)
    if empty:
        raise ValueError(
            "; ".join([f"No usable games in {', '.join(empty)}", *summary, *skipped])
        )
    stamp.write(CLEAN, snapshot, outputs)
    print(*summary, *skipped, sep="\n")
