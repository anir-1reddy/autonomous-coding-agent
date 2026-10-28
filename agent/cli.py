"""Command-line entry point: `python -m agent ...`.

Phase 2 implements only `cleanup`. Phase 4 adds `run`; phase 5 adds `replay`.
"""

from __future__ import annotations

import argparse
import sys

from agent.sandbox import SandboxError, cleanup


def build_parser() -> argparse.ArgumentParser:
    """The CLI surface. New subcommands are added here as phases land."""
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="Autonomous coding agent that works inside a Docker sandbox.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser(
        "cleanup",
        help="remove leftover sandbox containers created by this project",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)

    try:
        if args.command == "cleanup":
            removed = cleanup()
            if removed:
                print(f"Removed {len(removed)} leftover container(s): {', '.join(removed)}")
            else:
                print("No leftover sandbox containers.")
            return 0
    except SandboxError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
