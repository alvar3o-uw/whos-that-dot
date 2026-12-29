"""Find saved training runs."""

import json
from pathlib import Path

from . import stamp


def newest(version):
    """Return the folder of a version's newest finished run, or None."""
    for folder in sorted(Path("runs").glob("*/"), reverse=True):
        record = folder / "run.json"
        if record.exists() and json.loads(record.read_text()).get("version") == version:
            return folder


def find(version):
    """Return a version's newest run once its files are known to be up to date."""
    folder = newest(version)
    if not folder:
        command = stamp.rerun("train", version)
        raise ValueError(f"No {version} run found. Run whos-that-dot {command}")
    return folder, stamp.check(folder, "train")
