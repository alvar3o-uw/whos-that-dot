import json
from pathlib import Path

import numpy as np
import pytest
from conftest import made_up_game, wander
from PIL import Image

from whos_that_dot import final, gif, release, stamp, train


def _ten_player_game(player_ids, moments=600):
    tracks = {
        pid: wander(2.0 + 0.3 * i, shift=i * 7, moments=moments)
        for i, pid in enumerate(player_ids)
    }
    game = made_up_game(tracks, moments=moments)
    t = np.arange(moments, dtype=np.float32)
    game["ball"] = np.stack(
        [15.0 + 10.0 * np.sin(t / 25.0), 8.0 * np.cos(t / 30.0)], axis=1
    ).astype(np.float32)
    return game


def _setup_final_run(cleaned):
    ids = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    extra = """
[versions.final-2]
piles = ["training", "middle"]
random_start = 2
[versions.final-3]
piles = ["training", "middle"]
random_start = 3
[final]
versions = ["final-1", "final-2", "final-3"]
no_ball = "final-no-ball"
scrambled = "final-scrambled"
gif_version = "final-1"
square_feet = 3
"""
    Path("settings.toml").write_text(Path("settings.toml").read_text() + extra)
    paths = cleaned(
        [
            ("2026-02-01", _ten_player_game(ids), "0022500001"),
            ("2026-03-25", _ten_player_game(ids), "0022500002"),
            ("2026-04-03", _ten_player_game(ids), "0022500003"),
            ("2026-04-20", _ten_player_game(ids), "0042500001"),
        ]
    )
    players_file = Path("data/clean/players.json")
    players_file.write_text(
        json.dumps(
            {
                str(pid): {"name": f"Player {pid}", "roles": {"PG": 1}, "role": "PG"}
                for pid in ids
            }
        )
    )
    stamp.write(
        Path("data/clean"),
        stamp.start("clean", [], (Path("data/raw"), "download")),
        [
            *paths,
            Path("data/clean/report.json"),
            Path("data/clean/traded.json"),
            players_file,
        ],
    )
    for version in (
        "final-1",
        "final-2",
        "final-3",
        "final-no-ball",
        "final-scrambled",
    ):
        train.run(version)
    final.run(rehearse=False)
    return ids


def test_package_and_score_from_release_reproduces_report_and_gif(cleaned, tmp_path):
    _setup_final_run(cleaned)
    bundle = tmp_path / "release-v1"
    release.package(bundle)

    expected_files = {
        "final-1-weights.pt",
        "final-2-weights.pt",
        "final-3-weights.pt",
        "final-no-ball-weights.pt",
        "final-scrambled-weights.pt",
        "players.json",
        "settings.toml",
        "final-freeze.json",
        "final-report.json",
        "versions.json",
        "checksums.txt",
    }
    actual_files = {p.name for p in bundle.iterdir()}
    assert actual_files == expected_files

    # Reload from Release and reproduce the exact report
    reloaded = release.score_from_release(bundle)
    original = json.loads(Path("runs/final-report.json").read_text())
    assert Path("runs/release-report.json").exists()
    release._assert_reports_match(reloaded, original)

    # Mutating a single ablation metric or dropping playoffs must fail comparison
    mutated = json.loads(json.dumps(original))
    mutated["tests"]["no_ball"]["headline"]["accuracy"] = 0.0
    with pytest.raises(ValueError, match="no_ball"):
        release._assert_reports_match(reloaded, mutated)

    # GIF from Release also works
    gif_out = tmp_path / "from-release.gif"
    gif.run(out=gif_out, from_release=bundle)
    assert gif_out.exists()
    with Image.open(gif_out) as img:
        assert img.format == "GIF"
        assert getattr(img, "n_frames", 1) > 10


def test_package_refuses_non_empty_dir_and_post_freeze_settings_edit(cleaned, tmp_path):
    _setup_final_run(cleaned)
    non_empty = tmp_path / "existing"
    non_empty.mkdir()
    (non_empty / "private.env").write_text("SECRET=1")
    with pytest.raises(ValueError, match="new or empty"):
        release.package(non_empty)

    # Post-freeze edit to settings.toml must be refused
    Path("settings.toml").write_text(
        Path("settings.toml").read_text() + "\n# private note\n"
    )
    with pytest.raises(ValueError, match="changed after"):
        release.package(tmp_path / "fresh-bundle")


def test_score_from_release_refuses_tampered_omitted_symlink_or_missing_files(
    cleaned, tmp_path
):
    _setup_final_run(cleaned)
    bundle = tmp_path / "release-v1"
    release.package(bundle)

    # Omitting a weight line from checksums.txt must be refused
    checksums = bundle / "checksums.txt"
    orig_checksums = checksums.read_text()
    checksums.write_text(
        "\n".join(
            line
            for line in orig_checksums.splitlines()
            if "final-1-weights.pt" not in line
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="Missing required checksum entry"):
        release.score_from_release(bundle)
    checksums.write_text(orig_checksums)

    # Symlink escaping the bundle must be refused
    outside = tmp_path / "outside.pt"
    weights = bundle / "final-1-weights.pt"
    outside.write_bytes(weights.read_bytes())
    weights.unlink()
    weights.symlink_to(outside)
    with pytest.raises(ValueError, match="Symlink not allowed"):
        release.score_from_release(bundle)
    weights.unlink()
    weights.write_bytes(outside.read_bytes())

    # Tamper a weight file
    weights.write_bytes(weights.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        release.score_from_release(bundle)

    # Missing file
    weights.unlink()
    with pytest.raises(ValueError, match="Missing release file"):
        release.score_from_release(bundle)
