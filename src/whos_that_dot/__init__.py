import argparse
import sys
from importlib import import_module

from . import clean, download


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers()
    commands.add_parser(
        "download", help="Fetch and verify the tracking archive"
    ).set_defaults(run=download.run)
    commands.add_parser("clean", help="Save selected tracking games").set_defaults(
        run=clean.run
    )
    commands.add_parser("train", help="Train a tiny network").set_defaults(run=train)
    args = parser.parse_args()
    if not hasattr(args, "run"):
        parser.print_help()
        return
    try:
        args.run()
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(" ".join(str(error).splitlines()))


def train():
    """Load PyTorch only for the commands that need it."""
    import_module(".train", __package__).run()
