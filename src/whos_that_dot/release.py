"""Package GitHub Release assets and reproduce the final report from them."""

import json
import platform
import shutil
import tomllib
from importlib.metadata import version as pkg_version
from pathlib import Path

import numpy as np
import torch

from . import clips, final, piles, places, stamp, train

CLEAN = Path("data/clean")
FREEZE_PATH = Path("runs/final-freeze.json")
FINAL_REPORT_PATH = Path("runs/final-report.json")
RELEASE_REPORT_PATH = Path("runs/release-report.json")
COMPARISON_PATH = Path("runs/comparison.json")
REQUIRED_METADATA = (
    "players.json",
    "settings.toml",
    "final-freeze.json",
    "final-report.json",
    "versions.json",
)


def _check_regular_inside(path, root):
    """Reject symlinks, non-regular files, and paths escaping root."""
    if path.is_symlink():
        raise ValueError(f"Symlink not allowed in release bundle: {path}")
    if not path.exists():
        raise ValueError(f"Missing release file: {path}")
    if not path.is_file():
        raise ValueError(f"Non-regular file in release bundle: {path}")
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(resolved_root):
        raise ValueError(f"Release path escapes bundle directory: {path}")
    return resolved_path


def _settings_from_file(settings_path, section, version=None):
    """Read a settings section from an explicit settings.toml file."""
    data = tomllib.loads(Path(settings_path).read_text())
    config = dict(data[section])
    if version is not None and version != "base":
        versions = data.get("versions", {})
        if version not in versions:
            raise ValueError(f"Unknown version {version!r} in {settings_path}")
        config.update(versions[version])
    return config


def package(out_dir):
    """Collect the 5 final weights, public metadata, and SHA-256 checksums."""
    out_dir = Path(out_dir)
    if out_dir.is_symlink():
        raise ValueError(f"Release destination cannot be a symlink: {out_dir}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(
            f"Release destination must be a new or empty folder: {out_dir}"
        )
    if not FREEZE_PATH.exists() or not FINAL_REPORT_PATH.exists():
        raise ValueError(
            "Missing runs/final-freeze.json or runs/final-report.json; run score --final first"
        )
    freeze = json.loads(FREEZE_PATH.read_text())
    report = json.loads(FINAL_REPORT_PATH.read_text())
    if report.get("freeze_sha256") != stamp.fingerprint(FREEZE_PATH):
        raise ValueError("runs/final-report.json does not match runs/final-freeze.json")

    # Verify local metadata files still match the freeze before exporting.
    for path, expected_key in (
        (Path("settings.toml"), "settings_sha256"),
        (CLEAN / "players.json", "players_json_sha256"),
        (CLEAN / "traded.json", "traded_json_sha256"),
    ):
        if not path.exists():
            raise ValueError(f"Missing required release file: {path}")
        if stamp.fingerprint(path) != freeze[expected_key]:
            raise ValueError(f"{path} changed after runs/final-freeze.json was written")

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = freeze["final_config"]
    versions = [*cfg["versions"], cfg["no_ball"], cfg["scrambled"]]
    if len(set(versions)) != 5:
        raise ValueError("Final freeze must name 5 distinct versions")
    written = []

    for ver in versions:
        info = freeze["runs"][ver]
        src = Path("runs") / info["folder"] / "weights.pt"
        if not src.exists():
            raise ValueError(f"Missing frozen weights file: {src}")
        if stamp.fingerprint(src) != info["weights_sha256"]:
            raise ValueError(f"Weights checksum mismatch for {ver}: {src}")
        dst = out_dir / f"{ver}-weights.pt"
        shutil.copy2(src, dst)
        written.append(dst)

    for src, name in (
        (CLEAN / "players.json", "players.json"),
        (Path("settings.toml"), "settings.toml"),
        (FREEZE_PATH, "final-freeze.json"),
        (FINAL_REPORT_PATH, "final-report.json"),
    ):
        dst = out_dir / name
        shutil.copy2(src, dst)
        written.append(dst)

    if COMPARISON_PATH.exists():
        dst = out_dir / "comparison.json"
        shutil.copy2(COMPARISON_PATH, dst)
        written.append(dst)

    versions_info = {
        "python": platform.python_version(),
        "whos_that_dot": pkg_version("whos-that-dot"),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "matplotlib": pkg_version("matplotlib"),
        "pillow": pkg_version("pillow"),
        "git_commit": train.code_version(),
    }
    versions_path = out_dir / "versions.json"
    versions_path.write_text(json.dumps(versions_info, indent=2) + "\n")
    written.append(versions_path)

    lines = [
        f"{stamp.fingerprint(path)}  {path.name}"
        for path in sorted(written, key=lambda p: p.name)
    ]
    checksums_path = out_dir / "checksums.txt"
    checksums_path.write_text("\n".join(lines) + "\n")
    print(f"Packaged {len(written)} release files + checksums.txt in {out_dir}")
    return checksums_path


def verify_checksums(release_dir):
    """Verify every listed file and require all mandatory release assets exactly once."""
    release_dir = Path(release_dir)
    if release_dir.is_symlink() or not release_dir.is_dir():
        raise ValueError(f"Release folder must be a real directory: {release_dir}")
    checksums_path = _check_regular_inside(release_dir / "checksums.txt", release_dir)
    lines = [
        line.strip() for line in checksums_path.read_text().splitlines() if line.strip()
    ]
    if not lines:
        raise ValueError(f"Empty checksums file: {checksums_path}")

    verified = {}
    for line in lines:
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError(f"Malformed checksum line: {line}")
        expected, filename = parts[0], parts[1].strip()
        if Path(filename).name != filename or filename in (".", ".."):
            raise ValueError(f"Invalid release filename: {filename}")
        if filename in verified:
            raise ValueError(f"Duplicate checksum entry: {filename}")
        target = _check_regular_inside(release_dir / filename, release_dir)
        actual = stamp.fingerprint(target)
        if actual != expected:
            raise ValueError(
                f"Checksum mismatch for {filename}: expected {expected[:12]}, got {actual[:12]}"
            )
        verified[filename] = target

    for name in REQUIRED_METADATA:
        if name not in verified:
            raise ValueError(f"Missing required checksum entry: {name}")

    freeze = json.loads(verified["final-freeze.json"].read_text())
    cfg = freeze["final_config"]
    versions = [*cfg["versions"], cfg["no_ball"], cfg["scrambled"]]
    if len(cfg["versions"]) != 3 or len(set(versions)) != 5:
        raise ValueError("Release final-freeze.json must name 5 distinct versions")
    if cfg.get("gif_version") not in cfg["versions"]:
        raise ValueError("Release gif_version must be one of the main versions")

    for ver in versions:
        wname = f"{ver}-weights.pt"
        if wname not in verified:
            raise ValueError(f"Missing required checksum entry: {wname}")
        if stamp.fingerprint(verified[wname]) != freeze["runs"][ver]["weights_sha256"]:
            raise ValueError(f"Release weights {wname} do not match final-freeze.json")

    if stamp.fingerprint(verified["settings.toml"]) != freeze["settings_sha256"]:
        raise ValueError("Release settings.toml does not match final-freeze.json")
    if stamp.fingerprint(verified["players.json"]) != freeze["players_json_sha256"]:
        raise ValueError("Release players.json does not match final-freeze.json")
    return verified


def _assert_reports_match(got, published, path="report", tol=1e-6):
    """Recursively verify that every field of the reloaded report matches published."""
    if type(got) is not type(published):
        raise ValueError(
            f"Release reload mismatch at {path}: type {type(got).__name__} != {type(published).__name__}"
        )
    if isinstance(got, dict):
        if set(got) != set(published):
            raise ValueError(
                f"Release reload mismatch at {path}: keys {sorted(got)} != {sorted(published)}"
            )
        for key in sorted(got):
            _assert_reports_match(got[key], published[key], f"{path}.{key}", tol=tol)
    elif isinstance(got, list):
        if len(got) != len(published):
            raise ValueError(
                f"Release reload mismatch at {path}: len {len(got)} != {len(published)}"
            )
        for idx, (a, b) in enumerate(zip(got, published, strict=True)):
            _assert_reports_match(a, b, f"{path}[{idx}]", tol=tol)
    elif isinstance(got, float):
        if abs(got - published) > tol:
            raise ValueError(
                f"Release reload mismatch at {path}: {got:.6f} != {published:.6f}"
            )
    elif got != published:
        raise ValueError(f"Release reload mismatch at {path}: {got!r} != {published!r}")


def _rebuild_rival_table(clean_outputs, traded, listed, rules, rate, feet):
    """Rebuild the spots-only rival table from cleaned training + middle games."""
    old = set(traded["games"])
    allowed = [path for path in clean_outputs if Path(path).stem not in old]
    place = {player: idx for idx, player in enumerate(listed)}
    found_clips, found_labels = [], []
    for pile_name in rules.get("piles", ["training", "middle"]):
        for _, game in piles.games(allowed, pile_name):
            moments, players, _ = clips.cut(
                game, rules, rate, rules["training_step_seconds"]
            )
            labels = np.array([place.get(p, -1) for p in players.tolist()])
            keep = labels >= 0
            if keep.any():
                found_clips.append(moments[keep])
                found_labels.append(labels[keep])
    if not found_clips:
        raise ValueError("No training clips available to rebuild spots-only rival")
    return places.count(
        np.concatenate(found_clips), np.concatenate(found_labels), len(listed), feet
    )


def score_from_release(release_dir):
    """Verify Release weights and reproduce the five-test report on cleaned data."""
    release_dir = Path(release_dir)
    verified = verify_checksums(release_dir)
    clean_verified = stamp.check(CLEAN, "clean")

    freeze = json.loads(verified["final-freeze.json"].read_text())
    players_meta = json.loads(verified["players.json"].read_text())
    traded = json.loads((CLEAN / "traded.json").read_text())
    settings_path = verified["settings.toml"]
    cleaning = _settings_from_file(settings_path, "clean")
    rate = cleaning["moments_per_second"]

    cfg = freeze["final_config"]
    listed = freeze["players"]
    first_players = freeze["headline_players"]
    roles_by_player = {pid: info.get("role") for pid, info in players_meta.items()}

    main_versions = list(cfg["versions"])
    all_versions = [*main_versions, cfg["no_ball"], cfg["scrambled"]]
    models = {}
    for ver in all_versions:
        rules_v = _settings_from_file(settings_path, "train", ver)
        models[ver] = final.load_weights(
            verified[f"{ver}-weights.pt"], rules_v, rate, len(listed)
        )

    primary_rules = _settings_from_file(settings_path, "train", main_versions[0])
    feet = cfg["square_feet"]
    rival_table = _rebuild_rival_table(
        clean_verified.outputs, traded, listed, primary_rules, rate, feet
    )

    def predict_version(ver, moments, count, per_score, num_players):
        return final.predict_batches(
            models[ver], moments, count, per_score, num_players
        )

    def rival_fn(moments, sq_feet, count, per_score, num_players):
        return places.scores(moments, rival_table, sq_feet).reshape(
            count, per_score, num_players
        )

    report = final._evaluate_report(
        predict_version,
        rival_fn,
        clean_verified.outputs,
        cfg,
        primary_rules,
        rate,
        listed,
        first_players,
        roles_by_player,
        traded,
        pile="last",
        allow_locked=True,
        include_playoffs=True,
        freeze_sha=stamp.fingerprint(verified["final-freeze.json"]),
    )
    final._write_json(RELEASE_REPORT_PATH, report)
    final._print_summary(report, label="Release reload")

    published = json.loads(verified["final-report.json"].read_text())
    _assert_reports_match(report, published)
    print("Matches published final-report.json")
    return report


run = score_from_release
