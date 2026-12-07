"""List registered benchmark models and their execution modes."""

import argparse
from importlib import import_module

from . import MODEL_EXECUTIONS, model_specs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list")
    listing.add_argument("--execution", choices=MODEL_EXECUTIONS)
    listing.add_argument(
        "--model-module", help="Import a module that registers additional models"
    )
    args = parser.parse_args(argv)
    if args.model_module:
        import_module(args.model_module)
    for spec in model_specs(execution=args.execution):
        print(f"{spec.name}\t{spec.execution}")


if __name__ == "__main__":
    main()
