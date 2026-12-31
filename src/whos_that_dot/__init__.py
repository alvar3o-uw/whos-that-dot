import argparse
import sys
from importlib import import_module

from . import clean, compare, download


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers()
    commands.add_parser(
        "download", help="Fetch and verify the tracking archive"
    ).set_defaults(run=download.run)
    commands.add_parser("clean", help="Save selected tracking games").set_defaults(
        run=clean.run
    )
    train = commands.add_parser("train", help="Train a version of the network")
    train.add_argument("--version", help="A name from [versions] in settings.toml")
    train.set_defaults(run=lambda: run_with_pytorch("train", args.version))
    score = commands.add_parser("score", help="Score a version's newest run")
    score_mode = score.add_mutually_exclusive_group()
    score_mode.add_argument("--version", help="A name from [versions] in settings.toml")
    score_mode.add_argument(
        "--rehearse",
        action="store_true",
        help="Rehearse the five final tests on the middle pile",
    )
    score_mode.add_argument(
        "--final",
        action="store_true",
        help="Freeze rules and score the locked last and playoff piles once",
    )
    score.set_defaults(
        run=lambda: (
            run_with_pytorch("final", args.rehearse)
            if args.rehearse or args.final
            else run_with_pytorch("score", args.version)
        )
    )
    commands.add_parser(
        "compare", help="Compare the scored versions and pick one"
    ).set_defaults(run=compare.run)
    args = parser.parse_args()
    if not hasattr(args, "run"):
        parser.print_help()
        return
    try:
        args.run()
    except (OSError, ValueError, KeyError, TypeError) as error:
        sys.exit(" ".join(str(error).splitlines()))


def run_with_pytorch(command, *options):
    """Load PyTorch only for the commands that need it."""
    import_module(f".{command}", __package__).run(*options)
