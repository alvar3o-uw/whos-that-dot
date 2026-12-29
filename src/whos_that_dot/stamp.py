import hashlib
import json
import tomllib
from pathlib import Path


def fingerprint(path):
    """Hash a file in bounded blocks."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def settings(step):
    """Read one command's settings from the working directory."""
    with Path("settings.toml").open("rb") as file:
        return tomllib.load(file)[step]


def write(folder, step, inputs, code, outputs, *, previous=None, used=None):
    """Publish the step's stamp after all outputs are in place."""
    record = {
        "step": step,
        "previous": [str(previous[0]), previous[1]] if previous else None,
        "settings": settings(step) if used is None else used,
    }
    for group, paths in (("inputs", inputs), ("code", code), ("outputs", outputs)):
        record[group] = {str(path): fingerprint(path) for path in paths}
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / "stamp.json.tmp"
    temp.write_text(json.dumps(record, default=str, indent=2))
    temp.replace(folder / "stamp.json")


def check(folder, step):
    """Check ancestors first and name the earliest command needing a rerun."""
    path = folder / "stamp.json"
    problem = path
    try:
        record = json.loads(path.read_text())
        if record["step"] != step:
            raise ValueError
        previous = record["previous"]
        if previous:
            parent, command = previous
            check(Path(parent), command)
        problem = "settings.toml"
        current = json.loads(json.dumps(settings(step), default=str))
        saved = record["settings"]
        for key in current.keys() | saved.keys():
            problem = f"{step}.{key}"
            if key not in saved or key not in current or current[key] != saved[key]:
                raise ValueError
        for group in ("inputs", "code", "outputs"):
            problem = path
            for name, digest in record[group].items():
                problem = name
                if fingerprint(Path(name)) != digest:
                    raise ValueError
    except Stale:
        raise
    except OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError:
        raise Stale(f"{problem} missing or changed. Run whos-that-dot {step}") from None


class Stale(ValueError):
    """An earlier step must run again."""
