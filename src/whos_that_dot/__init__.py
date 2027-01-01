import argparse
import sys
from importlib import import_module

from . import clean, compare, download, season


def main() -> None:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers()
    commands.add_parser(
        "download", help="Fetch and verify the tracking archive"
    ).set_defaults(run=download.run)
    commands.add_parser("clean", help="Save selected tracking games").set_defaults(
        run=clean.run
    )
    reader = commands.add_parser(
        "clean-season", help="Clean a private copy of 2026-27 games"
    )
    reader.add_argument("--from", dest="folder", required=True)
    reader.set_defaults(run=lambda: season.run(args.folder))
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
    score_mode.add_argument(
        "--from-release",
        help="Verify and score downloaded Release weights against cleaned data",
    )
    score.set_defaults(
        run=lambda: (
            run_with_pytorch("release", args.from_release)
            if args.from_release
            else run_with_pytorch("final", args.rehearse)
            if args.rehearse or args.final
            else run_with_pytorch("score", args.version)
        )
    )
    season_cmd = commands.add_parser(
        "score-season", help="Score version 1's networks on 2026-27 games, once"
    )
    season_cmd.add_argument(
        "--check",
        action="store_true",
        help="First score last April's games as read from the new files",
    )
    season_cmd.set_defaults(run=lambda: run_with_pytorch("season_score", args.check))
    commands.add_parser(
        "compare", help="Compare the scored versions and pick one"
    ).set_defaults(run=compare.run)
    gif_cmd = commands.add_parser(
        "gif", help="Render an outcome-blind demo GIF of one real play"
    )
    gif_cmd.add_argument(
        "--out",
        default="assets/demo.gif",
        help="Output path for the animated GIF (default: assets/demo.gif)",
    )
    gif_cmd.add_argument(
        "--from-release",
        help="Load weights and metadata from a downloaded Release folder",
    )
    gif_cmd.add_argument(
        "--game-index",
        type=int,
        default=0,
        help="0-based index into locked last-pile games sorted by (date, game_id)",
    )
    gif_cmd.set_defaults(
        run=lambda: run_with_pytorch(
            "gif", args.out, args.from_release, args.game_index
        )
    )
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
