import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path


def fingerprint(path):
    """Hash a file in bounded blocks."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def settings(step):
    """Read one command's settings from the working directory."""
    with Path("settings.toml").open("rb") as file:
        return tomllib.load(file)[step]


@dataclass
class Verified:
    digest: str
    outputs: dict[str, str]
    settings: dict
    parent: Verified | None


def start(step, code, previous=None):
    """Capture source and verified parent outputs before processing."""
    record = {
        "step": step,
        "settings": settings(step),
        "code": {str(path): fingerprint(path) for path in code},
        "previous": None,
        "inputs": {},
    }
    if previous:
        folder, command = previous
        parent = check(folder, command)
        record["previous"] = [str(folder), command, parent.digest]
        record["inputs"] = parent.outputs
    return record


def write(folder, record, outputs, *, inputs=None):
    """Publish only if the files still match the versions used."""
    step = record["step"]
    if inputs is not None:
        record["inputs"] = {str(path): record["inputs"][str(path)] for path in inputs}
    record["outputs"] = {str(path): fingerprint(path) for path in outputs}
    try:
        for group in ("inputs", "code"):
            for name, digest in record[group].items():
                if fingerprint(Path(name)) != digest:
                    raise ValueError
        if record["previous"]:
            parent, _, digest = record["previous"]
            if fingerprint(Path(parent) / "stamp.json") != digest:
                raise ValueError
    except OSError, ValueError:
        raise Stale(f"Files changed. Run whos-that-dot {step}") from None
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / "stamp.json.tmp"
    temp.write_text(json.dumps(record, default=str, indent=2))
    temp.replace(folder / "stamp.json")


def check(folder, step):
    """Check ancestors first and name the earliest command needing a rerun."""
    path = folder / "stamp.json"
    problem = path
    try:
        content = path.read_bytes()
        record = json.loads(content)
        if record["step"] != step:
            raise ValueError
        previous = record["previous"]
        parent = None
        if previous:
            directory, command, digest = previous
            parent = check(Path(directory), command)
            problem = Path(directory) / "stamp.json"
            if parent.digest != digest:
                raise ValueError
        problem = "settings.toml"
        config = settings(step)
        current = json.loads(json.dumps(config, default=str))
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
        return Verified(
            hashlib.sha256(content).hexdigest(), record["outputs"], config, parent
        )
    except Stale:
        raise
    except OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError:
        raise Stale(f"{problem} missing or changed. Run whos-that-dot {step}") from None


class Stale(ValueError):
    """An earlier step must run again."""
