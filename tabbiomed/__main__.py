import argparse
from importlib import import_module
import sys


COMMANDS = {
    "data": "tabbiomed.data.__main__",
    "run": "tabbiomed.trainer.__main__",
    "jobs": "tabbiomed.slurm",
    "models": "tabbiomed.models.__main__",
    "results": "tabbiomed.results.__main__",
    "analyze": "tabbiomed.analysis.__main__",
}


def main():
    if len(sys.argv) > 1 and sys.argv[1] in COMMANDS:
        command = sys.argv.pop(1)
        try:
            return import_module(COMMANDS[command]).main()
        except ModuleNotFoundError as error:
            if command not in {"run", "analyze", "results"} or error.name not in {
                "torch",
                "optuna",
                "delu",
                "psutil",
            }:
                raise
            raise SystemExit(
                f"This command requires {error.name}. "
                'Install the training dependencies with uv pip install -e ".[train]".'
            ) from None
    parser = argparse.ArgumentParser(description="TabBioMed benchmark")
    parser.add_argument("command", choices=COMMANDS)
    parser.parse_args()


if __name__ == "__main__":
    main()
