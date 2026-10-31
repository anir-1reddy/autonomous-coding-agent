"""Benchmark runner: runs benchmark tasks in fresh sandboxes and records results.

What it does per run:
  1. creates ONE fresh Docker sandbox (workspace/<run_id>),
  2. copies the task's starter files (buggy code for bug fix tasks) into it,
  3. runs agent.run_agent with the task prompt from task.md,
  4. at verification time the loop copies tasks/<task>/tests_hidden in, runs
     the check command, and removes them again,
  5. writes one JSON file per run into the results directory.

Options:
  --models a,b     compare models (fallback list: a is primary)
  --repeat N       repeat each (task, model) N times (nondeterministic LLMs)
  --tasks a,b      run only these task ids (prefix match, e.g. 07 or 07_medium_lrucache)
  --limit N        run only the first N tasks of the (filtered) list
  --difficulty x   easy | medium | bugfix
  --text-mode      agent replies with ONE ```bash block per turn instead of
                   native tool calls (needed for weak tool-calling models)
  --max-steps N    override every task's step budget
  --delay S        seconds of sleep BETWEEN runs (free-tier rate limits)
  --out DIR        results directory (default: results)

Usage:  python bench/run_benchmark.py --limit 3 --delay 5

Exit codes: 0 = runs recorded (task failures are data, not an error),
1 = nothing was run, 2 = configuration error, 130 = Ctrl+C.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))  # runnable as `python bench/run_benchmark.py`

from agent.config import ConfigError, LimitsConfig, load_config
from agent.llm import LLMClient
from agent.loop import run_agent
from agent.sandbox import Sandbox, SandboxError, new_run_id

DEFAULT_OUT = ROOT / "results"
UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


# ---------------------------------------------------------------------------
# Task model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Task:
    """One benchmark task folder in a validated shape."""

    folder: Path
    id: str
    name: str
    difficulty: str
    check: str
    max_steps: int
    prompt: str

    @property
    def starter(self) -> Path:
        return self.folder / "starter"

    @property
    def hidden_tests(self) -> Path:
        return self.folder / "tests_hidden"

    @property
    def reference(self) -> Path:
        return self.folder / "reference"


def _load_metadata(folder: Path) -> dict[str, Any]:
    path = folder / "task.json"
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SystemExit(f"error: {path} is missing") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"error: {path} is not valid JSON: {exc}") from exc
    if not isinstance(metadata, dict):
        raise SystemExit(f"error: {path} must contain a JSON object")
    return metadata


def load_task(folder: Path) -> Task:
    """Load one task folder; hard-fails loudly instead of skipping it."""
    metadata = _load_metadata(folder)
    for key in ("id", "difficulty", "check", "max_steps"):
        if key not in metadata:
            raise SystemExit(f"error: {folder.name}/task.json lacks {key!r}")
    task_md = folder / "task.md"
    if not task_md.is_file():
        raise SystemExit(f"error: {folder.name}/task.md is missing")
    return Task(
        folder=folder,
        id=str(metadata["id"]),
        name=folder.name,
        difficulty=str(metadata["difficulty"]),
        check=str(metadata["check"]),
        max_steps=int(metadata["max_steps"]),
        prompt=task_md.read_text(encoding="utf-8"),
    )


def load_tasks(
    ids: list[str] | None = None,
    difficulty: str | None = None,
    limit: int | None = None,
    tasks_root: Path | None = None,
) -> list[Task]:
    """Load tasks, applying --tasks, --difficulty and --limit filters."""
    root = tasks_root if tasks_root is not None else ROOT / "tasks"
    folders = sorted(p for p in root.iterdir() if p.is_dir() and p.name[:2].isdigit())
    tasks = [load_task(folder) for folder in folders]
    if ids:
        wanted = {item.strip().lower() for item in ids}
        tasks = [
            task
            for task in tasks
            if task.name.lower() in wanted or task.id.lower() in wanted
        ]
        if not tasks:
            raise SystemExit(f"error: no task matches {', '.join(ids)}")
    if difficulty:
        tasks = [task for task in tasks if task.difficulty == difficulty]
        if not tasks:
            raise SystemExit(f"error: no tasks with difficulty {difficulty!r}")
    if limit is not None:
        tasks = tasks[:limit]
    if not tasks:
        raise SystemExit("error: no tasks selected")
    return tasks


# ---------------------------------------------------------------------------
# Result recording
# ---------------------------------------------------------------------------


def result_filename(task: Task, model: str, repeat: int, run_id: str) -> str:
    safe_model = UNSAFE.sub("-", model) or "default"
    return f"{task.id}_{safe_model}_rep{repeat}_{run_id}.json"


def write_result(out_dir: Path, result: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / result["result_file"]
    path.write_text(
        json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# LLM client with step counting (no agent/ code changes needed)
# ---------------------------------------------------------------------------


class CountingLLMClient:
    """Thin wrapper around LLMClient that counts chat() calls as steps."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls = 0

    @property
    def total_usage(self) -> Any:
        return self._inner.total_usage

    def chat(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        return self._inner.chat(*args, **kwargs)


# ---------------------------------------------------------------------------
# One benchmark run
# ---------------------------------------------------------------------------


def run_one_task(
    task: Task,
    model: str,
    config: Any,
    *,
    repeat: int = 0,
    text_mode: bool = False,
    max_steps: int | None = None,
    run_agent_fn: Any = run_agent,
    sandbox_factory: Any = Sandbox,
    llm_factory: Any = LLMClient,
) -> dict[str, Any]:
    """Run one task once and return the whole result record.

    All agent-facing dependencies are injectable so tests can run mocked.
    """
    llm_config = config.llm
    if model:
        remaining = tuple(
            item for item in llm_config.models if item != model
        )
        llm_config = type(llm_config)(
            **{**llm_config.__dict__, "models": (model, *remaining)}
        )
    client = CountingLLMClient(llm_factory(llm_config))

    run_id = new_run_id()
    sandbox = sandbox_factory(config.sandbox, run_id=run_id)
    result: dict[str, Any] = {
        "result_file": result_filename(task, model, repeat, run_id),
        "task": task.name,
        "task_id": task.id,
        "difficulty": task.difficulty,
        "model": model or llm_config.model,
        "repeat": repeat,
        "run_id": run_id,
        "text_mode": text_mode,
        "steps": None,
        "duration_seconds": None,
        "status": "error",
        "error": None,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    started = time.monotonic()
    try:
        sandbox.start()
    except SandboxError as exc:
        result["duration_seconds"] = round(time.monotonic() - started, 3)
        result["error"] = f"sandbox start failed: {exc}"
        return result

    try:
        # Buggy starter code lands in /workspace before the agent runs.
        if task.starter.is_dir():
            for name in sorted(p.name for p in task.starter.iterdir() if p.is_file()):
                shutil.copyfile(task.starter / name, sandbox.workspace / name)

        status = run_agent_fn(
            sandbox,
            task.prompt,
            max_steps=max_steps if max_steps is not None else task.max_steps,
            check_cmd=task.check,
            text_mode=text_mode,
            hidden_tests_dir=str(task.hidden_tests),
            limits=config.limits,
            llm_client=client,
        )
        result["status"] = status
    except (SandboxError, RuntimeError) as exc:
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
    except KeyboardInterrupt:
        result["status"] = "interrupted"
        result["error"] = "interrupted by user"
    finally:
        try:
            sandbox.stop()
        except SandboxError as exc:
            print(f"warning: sandbox stop failed: {exc}", file=sys.stderr)
        result["duration_seconds"] = round(time.monotonic() - started, 3)

    result["steps"] = client.calls
    usage = getattr(client, "total_usage", None)
    if usage is not None and hasattr(usage, "as_dict"):
        result["tokens"] = usage.as_dict()
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python bench/run_benchmark.py",
        description="Run benchmark tasks in fresh sandboxes and record results.",
    )
    parser.add_argument("--models", default=None, help="comma-separated model list")
    parser.add_argument("--repeat", type=int, default=1, help="runs per (task, model)")
    parser.add_argument("--tasks", default=None, help="comma-separated task ids/paths")
    parser.add_argument("--limit", type=int, default=None, help="first N tasks")
    parser.add_argument(
        "--difficulty", choices=("easy", "medium", "bugfix"), default=None
    )
    parser.add_argument(
        "--text-mode", action="store_true",
        help="agent writes one ```bash block per turn (weak tool calling)",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="step budget override")
    parser.add_argument(
        "--delay", type=float, default=0.0, help="sleep in seconds BETWEEN runs"
    )
    parser.add_argument("--out", default=None, help=f"results dir (default {DEFAULT_OUT})")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config()
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.repeat < 1:
        print("error: --repeat must be at least 1", file=sys.stderr)
        return 2
    if args.delay < 0:
        print("error: --delay cannot be negative", file=sys.stderr)
        return 2

    models = (
        [part.strip() for part in args.models.split(",") if part.strip()]
        if args.models
        else [config.llm.model or ""]
    )
    tasks = load_tasks(
        ids=args.tasks.split(",") if args.tasks else None,
        difficulty=args.difficulty,
        limit=args.limit,
    )

    out_dir = Path(args.out) if args.out else DEFAULT_OUT
    print(f"tasks: {[task.name for task in tasks]}")
    print(f"models: {models}, repeat: {args.repeat}, out: {out_dir}")

    written = 0
    try:
        for model in models:
            for repeat in range(args.repeat):
                for index, task in enumerate(tasks):
                    result = run_one_task(
                        task,
                        model,
                        config,
                        repeat=repeat,
                        text_mode=args.text_mode,
                        max_steps=args.max_steps,
                    )
                    path = write_result(out_dir, result)
                    written += 1
                    message = (
                        f"[{result['model']}] {result['task']}: {result['status']} "
                        f"in {result['duration_seconds']}s, "
                        f"steps={result['steps']}"
                    )
                    if result["error"]:
                        message += f" -- {result['error']}"
                    print(message, f"-> {path}")
                    is_last = (
                        result is not None
                        and model == models[-1]
                        and repeat == args.repeat - 1
                        and index == len(tasks) - 1
                    )
                    if args.delay and not is_last:
                        time.sleep(args.delay)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130

    print(f"wrote {written} result file(s) to {out_dir}")
    return 0 if written else 1


if __name__ == "__main__":
    raise SystemExit(main())
