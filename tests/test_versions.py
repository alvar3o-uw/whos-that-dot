import json
from pathlib import Path

import pytest

from whos_that_dot import stamp


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("settings.toml")
    path.write_text(
        "[train]\nwidth=120\nsteps=60\n[clean]\nwidth=10\n"
        "[choice]\nversion='bigger'\n[versions.bigger]\nwidth=240\n"
        "[versions.longer]\nsteps=90\n"
    )
    return path


def test_only_own_changes(config):
    assert stamp.settings("train", "bigger") == {"width": 240, "steps": 60}
    assert stamp.settings("train", "longer") == {"width": 120, "steps": 90}
    assert stamp.settings("train", "base") == {"width": 120, "steps": 60}
    assert stamp.settings("clean", "missing") == {"width": 10}


def test_unknown_version(config):
    with pytest.raises(ValueError, match="missing"):
        stamp.start("train", [], version="missing")


def test_unknown_setting(config):
    config.write_text(config.read_text() + "[versions.bad]\nwidh=10\n")
    with pytest.raises(ValueError, match="bad.*widh"):
        stamp.settings("train", "bad")


def test_chosen(config):
    assert stamp.settings("train") == {"width": 240, "steps": 60}
    stamp.write(Path("run"), stamp.start("train", []), [])
    saved = json.loads(Path("run/stamp.json").read_text())
    assert saved["version"] == "bigger"
    assert saved["settings"] == {"width": 240, "steps": 60}


def test_only_own_edits_matter(config):
    run = Path("run")
    stamp.write(run, stamp.start("train", [], version="longer"), [])
    config.write_text(config.read_text().replace("240", "300"))
    assert stamp.check(run, "train").settings == {"width": 120, "steps": 90}
    config.write_text(config.read_text().replace("90", "91"))
    with pytest.raises(stamp.Stale, match=r"train.steps.*train --version longer$"):
        stamp.check(run, "train")


def test_removed_version(config):
    run = Path("run")
    stamp.write(run, stamp.start("train", []), [])
    config.write_text("[train]\nwidth=240\nsteps=60\n")
    with pytest.raises(stamp.Stale, match="train --version bigger$"):
        stamp.check(run, "train")
