import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("folder", ["src", "data", "runs"])
def test_data_gate(tmp_path, folder):
    shutil.copy(Path(__file__).parents[1] / "check", tmp_path)
    for name in ("uv", "gitleaks"):
        stub = tmp_path / name
        stub.write_text("#!/bin/sh\nexit 0\n")
        stub.chmod(0o755)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    path = tmp_path / folder / "file"
    path.parent.mkdir()
    path.touch()
    subprocess.run(["git", "add", "-f", folder], cwd=tmp_path, check=True)
    result = subprocess.run(
        ["./check"],
        check=False,
        cwd=tmp_path,
        env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"),
        capture_output=True,
        text=True,
    )
    expected = "PASS data" if folder == "src" else "FAIL data"
    assert expected in result.stdout.splitlines()
    assert result.returncode == (0 if folder == "src" else 1)
