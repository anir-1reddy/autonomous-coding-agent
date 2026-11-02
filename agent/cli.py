"""Command-line entry point: `python -m agent ...`.

Phase 2 implements only `cleanup`. Phase 4 adds `run`; phase 5 adds `replay`.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from agent.config import ConfigError, load_config
from agent.display import print_run_plain, display_run
from agent.llm import LLMClient
from agent.logger import Logger, load_run, redact_run_log
from agent.sandbox import Sandbox, SandboxError, cleanup, new_run_id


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

    run_parser = sub.add_parser(
        "run",
        help="run the agent on a task inside a fresh Docker sandbox",
    )
    run_parser.add_argument(
        "task",
        nargs="+",
        help="the task in plain English (quote it)",
    )
    run_parser.add_argument(
        "--model",
        default=None,
        help="override the primary model (the rest stay as fallbacks)",
    )
    run_parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="override the step budget for this run",
    )
    run_parser.add_argument(
        "--check",
        dest="check_cmd",
        default=None,
        help='verification command run on finish (default: "pytest -q")',
    )
    run_parser.add_argument(
        "--repo",
        default=None,
        help="copy this local folder into the run workspace before starting",
    )
    run_parser.add_argument(
        "--allow-network",
        action="store_true",
        help="give the sandbox network access (off by default)",
    )
    run_parser.add_argument(
        "--text-mode",
        action="store_true",
        help="parse one ```bash block per turn instead of native tool calls",
    )
    run_parser.add_argument(
        "--plain",
        action="store_true",
        help="force plain text output, no rich display",
    )

    # Replay command
    replay_parser = sub.add_parser(
        "replay",
        help="Replay a past run step by step without calling the LLM or Docker",
    )
    replay_parser.add_argument(
        "run_path",
        metavar="PATH",
        nargs="?",
        default=None,
        help="Path to the run log file (runs/<run_id>.json)",
    )
    replay_parser.add_argument(
        "--last",
        action="store_true",
        help="Replay the most recent run log",
    )
    replay_parser.add_argument(
        "--plain",
        action="store_true",
        help="Force plain text output, no rich display",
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
        if args.command == "run":
            return handle_run(args)
        if args.command == "replay":
            return handle_replay(args)
    except SandboxError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    return 0


def handle_run(args: argparse.Namespace) -> int:
    """Create one sandbox, run the agent in it, and always stop the sandbox."""
    from agent.loop import run_agent

    config = load_config()

    llm_config = config.llm
    if args.model:
        remaining = tuple(m for m in llm_config.models if m != args.model)
        llm_config = replace(llm_config, models=(args.model, *remaining))

    limits = config.limits
    if args.max_steps is not None:
        limits = replace(limits, max_steps=args.max_steps)

    sandbox = Sandbox(
        config.sandbox,
        run_id=new_run_id(),
        allow_network=True if args.allow_network else None,
        output_limit=limits.output_limit,
    )

    task = " ".join(args.task)
    logger = Logger(
        task,
        {"provider": config.profile, "model": llm_config.model},
        runs_dir=config.sandbox.runs_root,
        run_id=sandbox.run_id,
    )
    logger.start_run(
        task,
        config={"provider": config.profile, "model": llm_config.model,
                "base_url": llm_config.base_url},
        model=llm_config.model,
    )
    print(f"[agent] task: {task}")
    print(f"[agent] run id: {sandbox.run_id}")
    print(f"[agent] model: {llm_config.model}")
    print(f"[agent] workspace: {sandbox.workspace}")

    try:
        sandbox.start()
    except SandboxError as exc:
        print(f"error: {exc}", file=sys.stderr)
        logger.finish("error", str(exc))
        return 1

    status = "error"
    try:
        status = run_agent(
            sandbox,
            task,
            max_steps=limits.max_steps,
            check_cmd=args.check_cmd,
            text_mode=args.text_mode or config.text_mode,
            repo_path=args.repo,
            limits=limits,
            llm_client=LLMClient(llm_config),
            logger=logger,
        )
    except KeyboardInterrupt:
        status = "interrupted"
        print("\n[agent] interrupted", file=sys.stderr)
    finally:
        try:
            sandbox.stop()
        except SandboxError as exc:
            print(f"warning: could not stop sandbox: {exc}", file=sys.stderr)
        logger.finish(status)

    print(f"\n[agent] finished with status: {status}")
    print(f"[agent] workspace kept at: {sandbox.workspace}")
    return 0 if status == "success" else 1


def handle_replay(args: argparse.Namespace) -> int:
    """Handle the replay command."""
    import os
    # Determine which run file to load
    if args.last:
        runs_dir = "runs"
        if not os.path.exists(runs_dir):
            print(f"ERROR: no runs directory found at {runs_dir}")
            return 1
        run_files = [f for f in os.listdir(runs_dir) if f.endswith(".json")]
        if not run_files:
            print(f"ERROR: no run log files found in {runs_dir}")
            return 1
        run_files.sort()
        run_file = os.path.join(runs_dir, run_files[-1])
    else:
        if not args.run_path:
            print("ERROR: --run-path is required for replay (except --last)")
            build_parser().print_help()
            sys.exit(1)
        run_file = args.run_path

    # Load the run log
    log = load_run(run_file)
    if log is None:
        print(f"ERROR: could not load run log from {run_file}")
        print("Possible reasons:")
        print("  - File is missing or not a valid JSON file")
        print("  - File is corrupted or incomplete (e.g. crashed run)")
        print("  - File has zero steps or is still running")
        return 1

    # Redact any remaining secrets before display
    log = redact_run_log(log)

    plain = getattr(args, "plain", False)
    display_run(log, plain=plain)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
