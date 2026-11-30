import argparse
from collections.abc import Sequence

_TASKS = (
    "validate-data",
    "train",
    "simulate-drift",
    "detect-drift",
    "report-drift",
)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="credit-risk")
    parser.add_argument("task", choices=_TASKS)
    args = parser.parse_args(argv)
    parser.error(f"{args.task} is scaffolded; its pipeline implementation is pending.")
