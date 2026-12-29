from pathlib import Path

import pytest

import whos_that_dot


@pytest.fixture
def chain(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("settings.toml").write_text("[download]\nsize=3\n[clean]\ngames=60\n")
    for name in ("input", "archive", "download.py", "game", "clean.py"):
        Path(name).write_text("a")
    stamp = whos_that_dot.stamp
    raw = Path(".")
    download = stamp.start("download", [Path("download.py")])
    download["inputs"] = {"input": stamp.fingerprint(Path("input"))}
    stamp.write(raw, download, [Path("archive")])
    clean = stamp.start("clean", [Path("clean.py")], (raw, "download"))
    stamp.write(Path("clean"), clean, [Path("game")])
    return stamp


@pytest.mark.parametrize(
    "name", ["input", "archive", "download.py", "size", "game", "games"]
)
def test_change(chain, name):
    if name in ("size", "games"):
        settings = Path("settings.toml")
        settings.write_text(settings.read_text().replace(name + "=", name + "=1"))
    else:
        Path(name).write_text("b")
    step = "clean" if name in ("game", "games") else "download"
    with pytest.raises(ValueError) as error:
        chain.check(Path("clean"), "clean")
    assert name in str(error.value)
    assert str(error.value).endswith(f"whos-that-dot {step}")


def test_unrelated(chain):
    with Path("settings.toml").open("a") as file:
        file.write("[train]\nplayers=99\n")
    chain.check(Path("clean"), "clean")


@pytest.mark.parametrize("content", [None, "{", "{}"])
def test_missing_or_unreadable(chain, content):
    path = Path("stamp.json")
    if content is None:
        path.unlink()
    else:
        path.write_text(content)
    with pytest.raises(ValueError, match=r"stamp.json.*whos-that-dot download$"):
        chain.check(Path("clean"), "clean")


def test_parent_rerun(cleaned):
    games = [("2026-01-19", {})]
    [game] = cleaned(games)
    stamp = whos_that_dot.stamp
    run = Path("run")
    training = stamp.start("train", [], (Path("data/clean"), "clean"))
    stamp.write(run, training, [], inputs=[game])
    cleaned(games)
    stamp.check(run, "train")
    cleaned([*games, ("2026-01-20", {})])
    with pytest.raises(stamp.Stale, match="Run whos-that-dot train$"):
        stamp.check(run, "train")
