import sys

import fire

from src.cli import RagCLI


def main() -> None:
    """Run the Fire CLI; Ctrl+C exits cleanly instead of a traceback."""
    try:
        fire.Fire(RagCLI)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
