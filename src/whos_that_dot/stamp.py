import hashlib
import json
import tomllib
from dataclasses import dataclass
from pathlib import Path


def fingerprint(path):
    """Hash a file in bounded blocks."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _read():
    with Path("settings.toml").open("rb") as file:
        return tomllib.load(file)


def _chosen(config):
    return config.get("choice", {}).get("version", "base")


def _resolve(config, step, version):
    base = config[step]
    if step != "train" or version == "base":
        return base
    versions = config.get("versions", {})
    if version not in versions:
        raise ValueError(f"Unknown version {version}")
    changes = versions[version]
    for key in changes:
        if key not in base:
            raise ValueError(f"Version {version}: unknown setting {key}")
    return base | changes


def settings(step, version=None):
    """Read one command's settings, defaulting to the chosen training version."""
    config = _read()
    if step == "train" and version is None:
        version = _chosen(config)
    return _resolve(config, step, version)


def chosen():
    """Name the version used when none is given."""
    return _chosen(_read())


def versions():
    """Name every version, base first, then in the settings file's order."""
    return ["base", *_read().get("versions", {})]


def rerun(step, version):
    """Write the command that makes a version's files again."""
    return step if version == chosen() else f"{step} --version {version}"


def _rerun(step, version, config):
    if step == "train" and version is not None and version != _chosen(config):
        return f"train --version {version}"
    return step


@dataclass
class Verified:
    digest: str
    outputs: dict[str, str]
    settings: dict
    parent: Verified | None


def start(step, code, previous=None, version=None):
    """Capture source and verified parent outputs before processing."""
    config = _read()
    if step == "train" and version is None:
        version = _chosen(config)
    record = {
        "step": step,
        "settings": _resolve(config, step, version),
        "code": {str(path): fingerprint(path) for path in code},
        "previous": None,
        "inputs": {},
    }
    if step == "train":
        record["version"] = version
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
        if step == "train":
            step = _rerun(step, record.get("version"), _read())
        raise Stale(f"Files changed. Run whos-that-dot {step}") from None
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / "stamp.json.tmp"
    temp.write_text(json.dumps(record, default=str, indent=2))
    temp.replace(folder / "stamp.json")


def check(folder, step):
    """Check ancestors first and name the earliest command needing a rerun."""
    path = folder / "stamp.json"
    problem = path
    rerun = step
    try:
        content = path.read_bytes()
        record = json.loads(content)
        if record["step"] != step:
            raise ValueError
        version = record.get("version", "base")
        previous = record["previous"]
        parent = None
        if previous:
            directory, command, digest = previous
            parent = check(Path(directory), command)
            problem = Path(directory) / "stamp.json"
            if parent.digest != digest:
                if step == "train":
                    rerun = _rerun(step, version, _read())
                raise ValueError
        problem = "settings.toml"
        config_file = _read()
        rerun = _rerun(step, version, config_file)
        config = _resolve(config_file, step, version)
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
        raise Stale(
            f"{problem} missing or changed. Run whos-that-dot {rerun}"
        ) from None


class Stale(ValueError):
    """An earlier step must run again."""
