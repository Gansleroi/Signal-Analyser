"""Interactive entry point for the signal analyser."""
from signal_analyser.cli import Cli, get_choice


def main() -> int:
    while True:
        Cli()
        if get_choice("Начать заново? [y / n]\n", ["y", "n"]) == "n":
            print("До свидания!")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
