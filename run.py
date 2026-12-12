"""Application entry point.

Usage:
    uv run python run.py train
    uv run python run.py predict
    uv run python run.py predict --input data/sample_input.csv
"""

import argparse
import sys
from pathlib import Path

from production_app.config import ConfigError, load_settings
from production_app.logging_config import get_logger, setup_logging
from production_app.main import run_prediction, run_training
from production_app.model_service import InvalidInputError, ModelNotFoundError

logger = get_logger("run")


def positive_int(text: str) -> int:
    """argparse type: accept only whole numbers of 1 or more."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {value}")
    return value


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line: which workflow to run and its options."""
    parser = argparse.ArgumentParser(description="Breast cancer classifier")
    subcommands = parser.add_subparsers(dest="command", required=True)

    subcommands.add_parser("train", help="Train, evaluate and save the pipeline")

    predict_parser = subcommands.add_parser(
        "predict", help="Load the saved pipeline and predict"
    )
    predict_parser.add_argument(
        "--input", type=Path, help="CSV file with samples (default: test-set rows)"
    )
    predict_parser.add_argument(
        "--n-samples",
        type=positive_int,
        default=5,
        help="Demo rows when no --input is given (1 or more)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the chosen workflow. Returns 0 on success, 1 on an expected failure."""
    args = parse_args(argv)
    try:
        settings = load_settings()
    except ConfigError as error:
        # A bad value in .env: show one clear line, not a traceback.
        setup_logging("INFO")
        logger.error("Configuration error: %s", error)
        return 1
    setup_logging(settings.log_level)

    try:
        if args.command == "train":
            run_training(settings)
        else:
            results = run_prediction(settings, args.input, args.n_samples)
            # The results are the program's output, not a log event, so they are
            # printed: they stay visible whatever LOG_LEVEL is set to.
            print(results.to_string())
    except (ModelNotFoundError, InvalidInputError, FileNotFoundError) as error:
        # Expected problems: log a clear message instead of a long traceback.
        # Any other (unexpected) error is not caught, so it is never hidden.
        logger.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
