"""Read a private copy of 2026-27 games and the last-pile controls."""

import json
import math
import re
import tomllib
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from datetime import date
from itertools import repeat
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

from . import clean, stamp

SEASON = Path("data/season-2026-27")
CHECK = Path("data/season-check")


def document(path, limit):
    if path.stat().st_size > limit:
        raise ValueError(f"{path.name} too large")
    return json.loads(path.read_bytes())


def roster(folder, number, control):
    import numpy as np

    if control:
        with np.load(clean.CLEAN / f"{number}.npz") as data:
            return date.fromisoformat(str(data["date"])), dict(
                zip(data["player_ids"].tolist(), data["team_ids"].tolist(), strict=True)
            )
    game = document(folder / "boxscore.json", 1_000_000)["game"]
    if "gameId" in game and game["gameId"] != number:
        raise ValueError("wrong game id in boxscore")
    day = date.fromisoformat(game["gameEt"][:10])
    teams = {}
    for side in ("homeTeam", "awayTeam"):
        team = game[side]
        if team.get("teamId") is None:
            continue
        for player in team["players"]:
            if player.get("personId") is not None:
                teams[int(player["personId"])] = int(team["teamId"])
    return day, teams


def clocks(folder):
    events = []
    for event in document(folder / "companion_events.json", 20_000_000):
        if not isinstance(event, dict) or event.get("event") != "Time#show":
            continue
        try:
            ts = event["timestamp"]
            meta = event["metadata"]
            running = meta["gameClockRunning"]
            period = int(str(meta["period"]))
            clock = meta["gameClockTime"]
            if not re.fullmatch(r"(?:[0-9]+:)?[0-9]+(?:\.[0-9]+)?", clock):
                continue
            minutes, separator, seconds = clock.rpartition(":")
            if separator and float(seconds) >= 60:
                continue
            ms = (int(minutes or 0) * 60 + float(seconds)) * 1000
            if type(ts) is int and type(running) is bool and math.isfinite(ms):
                events.append((ts, period, ms, running))
        except KeyError, TypeError, ValueError, OverflowError:
            continue
    if not events:
        raise ValueError("no clock events")
    events.sort(key=lambda event: event[0])
    return events


def rows(path):
    import pyarrow.parquet as pq

    if path.stat().st_size > 50_000_000:
        raise ValueError("parquet exceeds 50 MB")
    columns = ["game_id", "ts", "entity", "on_court", "x", "y", "filled"]
    try:
        with pq.ParquetFile(path) as source:
            if source.metadata.num_rows > 1_000_000:
                raise ValueError("too many rows")
            if not set(columns).issubset(source.schema.names):
                raise ValueError("missing parquet columns")
            for batch in source.iter_batches(columns=columns, use_threads=False):
                yield from zip(
                    *(column.to_pylist() for column in batch.columns), strict=True
                )
    except OSError:
        raise ValueError("invalid parquet") from None


def frames(path, number, teams, repairs):
    frames_by_time = {}
    unknown = set()
    for game, ts, entity, on, x, y, filled in rows(path):
        if game != number:
            raise ValueError("wrong game id")
        if filled:
            continue
        if type(ts) is not int:
            raise ValueError("invalid tracking timestamp")
        if ts not in frames_by_time:
            frames_by_time[ts] = clean.Frame(ts, None, None, {})
        frame = frames_by_time[ts]
        xy = clean.position({"xyz": (x, y)})
        if xy:
            xy = xy[0] / 12, xy[1] / 12
        if entity == "ball":
            frame.ball = xy
        elif on is True and entity is not None:
            player = int(entity)
            if player in teams:
                frame.players[player] = teams[player], xy
            else:
                unknown.add(player)
    for player in sorted(unknown):
        repairs.append(f"left out player {player}: unknown team")
    return frames_by_time


def read_periods(path, number, teams, rate, repairs):
    events = clocks(path.parent / number)
    times = [event[0] for event in events]
    tracking = frames(path, number, teams, repairs)
    periods = {}
    for ts in sorted(tracking):
        i = bisect_right(times, ts) - 1
        if i < 0:
            continue
        start, p, ms, running = events[i]
        if not 1 <= p <= 14:
            continue
        frame = tracking[ts]
        frame.clock = max(0, ms - (ts - start)) if running else ms
        if p not in periods:
            periods[p] = clean.Period(ts)
        periods[p].add(frame, rate)

    kept = {}
    for period, recording in periods.items():
        recording.record(recording.pending, rate)
        if recording.end is None:
            if recording.finish - recording.start >= 600_000:
                repairs.append(f"dropped period {period}: clock never moves")
            continue
        if recording.end - recording.start > 10_800_000:
            raise ValueError("invalid period duration")
        if recording.finish - recording.end >= 600_000:
            repairs.append(f"trimmed period {period} after clock stopped")
        kept[period] = {
            i: v for i, v in recording.slots.items() if i <= recording.last_slot
        }
    if not kept:
        raise ValueError("clock never moves")
    dropped = sum(recording.dropped for recording in periods.values())
    if dropped:
        repairs.append(clean.dropped_frames(dropped))
    return kept


@contextmanager
def atomic(path):
    with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as file:
        yield file
        file.close()
        Path(file.name).replace(path)


def save(number, source, output, settings):
    import numpy as np

    repairs = []
    try:
        day, teams = roster(source / number, number, output == CHECK)
        if output == SEASON and day > settings["season"]["last_day"]:
            return "left_out", None, []
        config = settings["clean"]
        rate = config["moments_per_second"]
        periods = read_periods(
            source / f"tracking_{number}.parquet", number, teams, rate, repairs
        )
        data = clean.arrays(periods, math.floor(rate * config["longest_gap_seconds"]))
    except FileNotFoundError:
        return "refused", "missing game file", []
    except OSError:
        return "refused", "unreadable game file", []
    except (
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
        BadZipFile,
        EOFError,
    ) as error:
        reason = " ".join(str(error).splitlines())[:120]
        return "refused", reason if reason and "/" not in reason else "invalid game", []
    path = output / f"{number}.npz"
    with atomic(path) as file:
        np.savez(file, game_id=number, date=day.isoformat(), **data)
    return "saved", len(periods) < 4, repairs


def run(folder):
    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError:
        raise ValueError("clean-season requires pyarrow. Run uv sync --dev") from None
    source = Path(folder) / "tracking_data"
    for output in (SEASON, CHECK):
        target = output.resolve()
        if (
            target.is_relative_to(Path(folder).resolve())
            or target.is_relative_to(clean.CLEAN.resolve())
            or target.is_relative_to(Path("runs").resolve())
        ):
            raise ValueError("season output overlaps a protected folder")
    games = sorted(
        match[1]
        for path in source.iterdir()
        if (match := re.fullmatch(r"tracking_(00226[0-9]{5})\.parquet", path.name))
    )
    controls = sorted(
        json.loads((clean.CLEAN / "report.json").read_text())["last"]["saved"]
    )
    settings = {
        "season": tomllib.loads(Path("season.toml").read_text())["season"],
        "clean": {
            key: value
            for key, value in stamp.settings("clean").items()
            if key in ("moments_per_second", "longest_gap_seconds")
        },
    }
    code = {
        path.name: stamp.fingerprint(path)
        for path in (
            Path(__file__),
            Path(clean.__file__),
            Path(stamp.__file__),
            Path(__file__).with_name("__init__.py"),
        )
    }
    for output in (SEASON, CHECK):
        output.mkdir(parents=True, exist_ok=True)
        (output / "report.json").unlink(missing_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        for output, numbers in ((SEASON, games), (CHECK, controls)):
            report = {
                "saved": [],
                "short": [],
                "repaired": {},
                "refused": {},
                "left_out": [],
                "settings": settings,
                "code": code,
                "outputs": {},
            }
            results = pool.map(
                save, numbers, repeat(source), repeat(output), repeat(settings)
            )
            for number, (status, detail, repairs) in zip(numbers, results):
                if status == "refused":
                    report["refused"][number] = detail
                    continue
                report[status].append(number)
                if status == "saved":
                    path = output / f"{number}.npz"
                    report["outputs"][str(path)] = stamp.fingerprint(path)
                    if detail:
                        report["short"].append(number)
                    if repairs:
                        report["repaired"][number] = repairs
            for path in output.glob("*.npz"):
                if str(path) not in report["outputs"]:
                    path.unlink()
            with atomic(output / "report.json") as file:
                file.write(json.dumps(report, indent=2, default=str).encode())
            print(
                f"{output}: {len(report['saved'])} saved, {len(report['refused'])} refused"
            )
