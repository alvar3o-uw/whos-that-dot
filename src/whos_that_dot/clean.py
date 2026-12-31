import gzip
import json
import math
import re
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from itertools import repeat
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from . import piles, stamp

CLOSE_GAP_MS = 150
MAX_SPAN_MS = 700
JUMP_FEET = 3
RETURN_FRACTION = 0.5
MIN_JUMPERS = 3
MIN_SHARE = 0.30

MAX_PLAYERS = 100
MAX_MOMENTS = 200_000

RAW = Path("data/raw")
ZIP = RAW / "archive.zip"
CLEAN = Path("data/clean")
GAME = re.compile(
    r"NBA-2025-26-all-Tracking/games/([0-9]{4}-[0-9]{2}-[0-9]{2})/(00[245][0-9]{7})/tracking\.jsonl\.gz"
)


def choose(config):
    games = []
    groups = {name: [] for name in (*piles.NAMES, None)}
    with ZipFile(ZIP) as archive:
        for entry in archive.infolist():
            match = GAME.fullmatch(entry.orig_filename)
            if match:
                day, number = match.groups()
                try:
                    games.append((date.fromisoformat(day), number, entry))
                except ValueError:
                    groups[None].append((None, number, entry))
    games.sort(key=lambda game: game[:2])
    for game in games:
        groups[piles.pile(game[1], game[0], config)].append(game)
    yield from groups.items()


def position(item):
    if item and item.get("xyz"):
        x, y = item["xyz"][:2]
        if x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
            return x, y


def metadata(archive, entry):
    name = entry.filename.rsplit("/", 1)[0] + "/metadata.json"
    info = archive.getinfo(name)
    if info.file_size > 1_000_000:
        raise ValueError("metadata.json too large")
    with archive.open(info) as source:
        return json.loads(source.read(1_000_000))


def team_id(archive, entry, side):
    try:
        team = metadata(archive, entry)["game"][side + "Team"]["teamId"]
    except (
        KeyError,
        TypeError,
        ValueError,
        RecursionError,
        BadZipFile,
        OSError,
        zlib.error,
    ):
        raise ValueError("missing or invalid metadata.json") from None
    if type(team) is not int:
        raise ValueError("invalid team ID in metadata.json")
    return team


@dataclass
class Frame:
    timestamp: int
    clock: float | None
    ball: tuple | None
    players: dict

    def out_of_place(self, before, after):
        if (
            min(self.timestamp - before.timestamp, after.timestamp - self.timestamp)
            >= CLOSE_GAP_MS
        ):
            return False
        if after.timestamp - before.timestamp > MAX_SPAN_MS:
            return False

        checkable = jumping = 0
        for player in (
            self.players.keys() & before.players.keys() & after.players.keys()
        ):
            start = before.players[player][1]
            here = self.players[player][1]
            end = after.players[player][1]
            if start is None or here is None or end is None:
                continue
            checkable += 1
            smaller = min(math.dist(start, here), math.dist(here, end))
            if (
                smaller > JUMP_FEET
                and math.dist(start, end) < RETURN_FRACTION * smaller
            ):
                jumping += 1
        return jumping >= MIN_JUMPERS and jumping >= MIN_SHARE * checkable


def dropped_frames(count):
    unit = "frame" if count == 1 else "frames"
    return f"dropped {count} out-of-place {unit}"


@dataclass
class Period:
    start: int
    slots: dict = field(default_factory=dict)
    previous: float | None = None
    end: int | None = None
    last_slot: int = 0
    finish: int = 0

    before: Frame | None = None
    pending: Frame | None = None
    dropped: int = 0

    def add(self, frame, rate):
        if self.pending is not None:
            if self.before is not None and self.pending.out_of_place(
                self.before, frame
            ):
                self.dropped += 1
            else:
                self.record(self.pending, rate)
        # Even a dropped frame is the next candidate's original neighbour.
        self.before, self.pending = self.pending, frame

    def record(self, frame, rate):
        timestamp = frame.timestamp
        clock = frame.clock
        elapsed = timestamp - self.start
        if elapsed < 0:
            raise ValueError("invalid period duration")
        self.finish = timestamp
        slot = round(elapsed * rate / 1000)
        moving = False
        if clock is not None and math.isfinite(clock):
            moving = self.previous is not None and clock < self.previous
            self.previous = clock
        if moving:
            self.end = timestamp
            self.last_slot = slot
        elif self.end is not None and slot == self.last_slot:
            # A stopped row must not overwrite the last moving sample.
            return
        self.slots[slot] = clock, frame.ball, frame.players


def read_periods(stream, number, rate, archive, entry, repairs):
    teams = {}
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
        if period not in periods:
            periods[period] = Period(timestamp)
        players = {}
        for side in ("home", "away"):
            for player in row[side + "_players"]:
                if player["on_court"] is True:
                    team = player.get("team_id")
                    if team is None:
                        if side not in teams:
                            teams[side] = team_id(archive, entry, side)
                        team = teams[side]
                    players[int(player["player_id"])] = (int(team), position(player))
        periods[period].add(
            Frame(timestamp, row["game_clock_ms"], position(row["ball"]), players), rate
        )
    if not periods:
        raise ValueError("no period rows")
    for recording in periods.values():
        recording.record(recording.pending, rate)
    dropped = sum(recording.dropped for recording in periods.values())
    if teams:
        repairs.append("restored team IDs from metadata.json")
    kept = {}
    for period, recording in periods.items():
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
    return kept, dropped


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
    for slots in periods.values():
        length += max(slots) + 1
        for _, _, lineup in slots.values():
            for player, (team, _) in lineup.items():
                teams[player] = team
        if len(teams) > MAX_PLAYERS or length > MAX_MOMENTS:
            raise ValueError("too many players or moments")
    if not teams:
        raise ValueError("no on-court players")
    index = {player: i for i, player in enumerate(sorted(teams))}
    try:
        player_ids = np.array(list(index), dtype=np.int64)
        team_ids = np.array([teams[i] for i in index], dtype=np.int64)
    except OverflowError:
        raise ValueError("ID too large for a player or team") from None
    period = np.empty(length, dtype=np.int32)
    clock = np.full(length, np.nan, dtype=np.float32)
    ball = np.full((length, 2), np.nan, dtype=np.float32)
    players = np.full((len(index), length, 2), np.nan, dtype=np.float32)
    offset = 0
    for p, slots in periods.items():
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
    running = (period[1:] == period[:-1]) & (clock[1:] < clock[:-1])
    appeared = np.zeros(len(index), dtype=bool)
    offset = 0
    for slots in periods.values():
        for slot, (_, _, lineup) in slots.items():
            t = offset + slot
            if t and running[t - 1]:
                for player in lineup:
                    appeared[index[player]] = True
        offset += max(slots) + 1
    return {
        "appeared": appeared,
        "period": period,
        "clock": clock,
        "ball": ball,
        "ball_seen": interpolate(ball, period, steps),
        "player_ids": player_ids,
        "team_ids": team_ids,
        "players": players,
        "players_seen": np.stack(
            [interpolate(track, period, steps) for track in players]
        ),
    }


def save(game, config):
    import numpy as np

    day, number, entry = game
    rate = config["moments_per_second"]
    repairs = []
    try:
        if entry.compress_size > 50_000_000:
            raise ValueError("packed size exceeds 50 MB")
        with (
            ZipFile(ZIP) as archive,
            archive.open(entry) as packed,
            gzip.open(packed) as stream,
        ):
            periods, dropped = read_periods(
                stream, number, rate, archive, entry, repairs
            )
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
        IndexError,
    ) as error:
        return (
            " ".join(str(error).splitlines())[:120] or "invalid tracking",
            repairs,
            False,
            0,
        )
    path = CLEAN / f"{number}.npz"
    temp = path.with_suffix(".npz.tmp")
    with temp.open("wb") as file:
        np.savez(file, game_id=number, date=day.isoformat(), **data)
    temp.replace(path)
    return None, repairs, len(periods) < 4, dropped


def traded(report, config):
    import numpy as np

    appearances = {}
    for name in ("training", "middle"):
        for number in report[name]["saved"]:
            with np.load(CLEAN / f"{number}.npz") as data:
                played = data["appeared"]
                for player, team in zip(
                    data["player_ids"][played], data["team_ids"][played]
                ):
                    teams = appearances.setdefault(str(player), {})
                    teams.setdefault(int(team), []).append(number)

    players = {}
    games = set()
    for player, teams in appearances.items():
        if len(teams) != 2:
            continue
        old, new = teams
        if (
            len(teams[old]) >= config["traded_old_games"]
            and len(teams[new]) >= config["traded_new_games"]
        ):
            players[player] = {
                "old_team": old,
                "new_team": new,
                "old_games": teams[old],
            }
            games.update(teams[old])
    return {"players": players, "games": sorted(games)}


def add_players(players, archive, entry):
    try:
        roster = metadata(archive, entry).get("players")
    except KeyError, ValueError, TypeError, OSError, BadZipFile, zlib.error:
        return
    if not isinstance(roster, dict):
        return
    for player_id, player in roster.items():
        if not isinstance(player, dict):
            continue
        record = players.setdefault(player_id, {"name": "", "roles": {}})
        if player.get("name"):
            record["name"] = player["name"]
        role = player.get("position")
        if role:
            roles = record["roles"]
            roles[role] = roles.get(role, 0) + 1


def write_json(name, data):
    path = CLEAN / name
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)
    return path


def run():
    snapshot = stamp.start(
        "clean",
        [Path(__file__), Path(stamp.__file__), Path(piles.__file__)],
        (RAW, "download"),
    )
    config = snapshot["settings"]
    rate = config["moments_per_second"]
    if (
        not isinstance(rate, int)
        or rate <= 0
        or not 0 <= config["longest_gap_seconds"] < float("inf")
    ):
        raise ValueError("Invalid clean sampling rate or gap")
    piles.validate(config)
    try:
        ranges = dict(choose(config))
    except BadZipFile:
        raise ValueError("Invalid archive.zip") from None
    left_out = [number for _, number, _ in ranges.pop(None)]
    games = [game for group in ranges.values() for game in group]
    chosen = {number for _, number, _ in games}
    if len(chosen.union(left_out)) != len(games) + len(left_out):
        raise ValueError("Duplicate game ID selected")
    CLEAN.mkdir(parents=True, exist_ok=True)
    (CLEAN / "stamp.json").unlink(missing_ok=True)
    for path in CLEAN.glob("*.npz"):
        if path.stem not in chosen and path.is_file():
            path.unlink()
    outputs = []
    summary = []
    details = []
    trimmed = 0
    dropped = 0
    report = {"left_out": left_out}
    empty = []
    players = {}
    with ZipFile(ZIP) as archive, ProcessPoolExecutor(max_workers=6) as pool:
        results = pool.map(save, games, repeat(config))
        for name, group in ranges.items():
            saved = []
            short = []
            repaired = {}
            refused = {}
            report[name] = {
                "saved": saved,
                "short": short,
                "repaired": repaired,
                "refused": refused,
            }
            for (_, number, entry), (error, repairs, is_short, count) in zip(
                group, results
            ):
                path = CLEAN / f"{number}.npz"
                if error:
                    path.unlink(missing_ok=True)
                    refused[number] = error
                    details.append(f"{number}: refused: {error}")
                    continue
                outputs.append(path)
                saved.append(number)
                if name in ("training", "middle"):
                    add_players(players, archive, entry)
                if is_short:
                    short.append(number)
                for repair in repairs:
                    if repair.startswith("trimmed period "):
                        trimmed += 1
                    else:
                        details.append(f"{number}: {repair}")
                if count:
                    dropped += count
                    repairs.append(dropped_frames(count))
                if repairs:
                    repaired[number] = repairs
            summary.append(
                f"{name}: {len(saved)} saved of {len(group)}, {len(short)} short"
            )
            if not saved and name in ("training", "middle"):
                empty.append(name)
    details.extend(f"{number}: left out" for number in left_out)
    path = write_json("report.json", report)
    if dropped:
        summary.append(f"{dropped_frames(dropped)}, see {path}")
    if trimmed:
        unit = "period" if trimmed == 1 else "periods"
        summary.append(f"{trimmed} trimmed {unit}, see {path}")
    if empty:
        raise ValueError(
            "; ".join([f"No usable games in {', '.join(empty)}", *summary, *details])
        )
    trades = traded(report, config)
    summary.append(
        f"{len(trades['players'])} traded players, {len(trades['games'])} old-team games"
    )
    traded_path = write_json("traded.json", trades)
    for player in players.values():
        roles = player["roles"]
        player["role"] = min(roles, key=lambda role: (-roles[role], role), default=None)
    players_path = write_json("players.json", players)
    stamp.write(CLEAN, snapshot, [*outputs, path, traded_path, players_path])
    print(*summary, *details, sep="\n")
