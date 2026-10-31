"""Benchmark report: aggregates result files and writes results.md + results.csv.

Reads every *.json file in a results directory, prints a live summary to the
terminal, and writes:

  results.md   - human-readable tables (per-run, per-task, overall)
  results.csv  - one row per benchmark run

Real numbers only. The report refuses to invent anything: rows come from the
result files recorded by bench/run_benchmark.py.

Usage:  python bench/report.py [RESULTS_DIR] [--out DIR]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "results"


def load_results(directory: Path) -> list[dict]:
    """Read every result JSON; sort by task then model then run id."""
    if not directory.is_dir():
        print(f"error: results directory not found: {directory}", file=sys.stderr)
        raise SystemExit(1)
    results = []
    for path in sorted(directory.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            print(f"warning: skipping {path.name}: {exc}", file=sys.stderr)
            continue
        if isinstance(data, dict) and "status" in data and "task" in data:
            data.setdefault("result_file", path.name)
            results.append(data)
        else:
            print(f"warning: {path.name} is not a benchmark result; skipped", file=sys.stderr)
    if not results:
        print(f"error: no benchmark results found in {directory}", file=sys.stderr)
        raise SystemExit(1)
    return results


def rate(successes: int, total: int) -> str:
    if not total:
        return "n/a"
    return f"{successes / total:.0%}"


def summarize(results: list[dict]) -> dict:
    statuses =Counter(str(item["status"]) for item in results)
    durations = [
        float(item["duration_seconds"])
        for item in results
        if item.get("duration_seconds") is not None
    ]
    steps = [int(item["steps"]) for item in results if item.get("steps") is not None]
    tokens = [
        int(item["tokens"]["total_tokens"])
        for item in results
        if item.get("tokens") and item["tokens"].get("total_tokens") is not None
    ]
    per_task: dict[str, Counter] = {}
    per_difficulty: dict[str, Counter] = {}
    per_model: dict[str, Counter] = {}
    for item in results:
        per_task.setdefault(str(item["task"]), Counter())[str(item["status"])] += 1
        per_difficulty.setdefault(str(item["difficulty"]), Counter())[str(item["status"])] += 1
        per_model.setdefault(str(item["model"]), Counter())[str(item["status"])] += 1
    failures = Counter(
        str(item.get("error") or item["status"])
        for item in results
        if item["status"] != "success"
    )
    return {
        "runs": len(results),
        "statuses": statuses,
        "successes": statuses.get("success", 0),
        "durations": durations,
        "steps": steps,
        "tokens": tokens,
        "per_task": per_task,
        "per_difficulty": per_difficulty,
        "per_model": per_model,
        "failures": failures,
    }


def avg(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def render_markdown(results: list[dict], summary: dict) -> str:
    lines: list[str] = []
    lines.append("# Benchmark results")
    lines.append("")
    lines.append(f"*{summary['runs']} run(s) recorded.*")
    lines.append("")
    lines.append("## Overall")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("|---|---|")
    lines.append(f"| runs | {summary['runs']} |")
    lines.append(f"| successes | {summary['successes']} |")
    lines.append(f"| success rate | {rate(summary['successes'], summary['runs'])} |")
    lines.append(f"| avg duration (s) | {avg(summary['durations'])} |")
    lines.append(f"| avg steps | {avg([float(s) for s in summary['steps']])} |")
    lines.append(f"| avg total tokens | {avg([float(t) for t in summary['tokens']])} |")
    lines.append("")

    lines.append("## Per task")
    lines.append("")
    lines.append("| task | difficulty | runs | successes | rate |")
    lines.append("|---|---|---|---|---|")
    for task in sorted(summary["per_task"]):
        counter = summary["per_task"][task]
        difficulty = next(
            (str(item["difficulty"]) for item in results if item["task"] == task),
            "",
        )
        runs = sum(counter.values())
        lines.append(
            f"| {task} | {difficulty} | {runs} | {counter.get('success', 0)} "
            f"| {rate(counter.get('success', 0), runs)} |"
        )
    lines.append("")

    lines.append("## Per difficulty")
    lines.append("")
    lines.append("| difficulty | runs | successes | rate |")
    lines.append("|---|---|---|---|")
    for difficulty in sorted(summary["per_difficulty"]):
        counter = summary["per_difficulty"][difficulty]
        runs = sum(counter.values())
        lines.append(
            f"| {difficulty} | {runs} | {counter.get('success', 0)} "
            f"| {rate(counter.get('success', 0), runs)} |"
        )
    lines.append("")

    lines.append("## Per model")
    lines.append("")
    lines.append("| model | runs | successes | rate |")
    lines.append("|---|---|---|---|")
    for model in sorted(summary["per_model"]):
        counter = summary["per_model"][model]
        runs = sum(counter.values())
        lines.append(
            f"| {model} | {runs} | {counter.get('success', 0)} "
            f"| {rate(counter.get('success', 0), runs)} |"
        )
    lines.append("")

    lines.append("## Failure reasons")
    lines.append("")
    if summary["failures"]:
        lines.append("| reason | count |")
        lines.append("|---|---|")
        for reason, count in summary["failures"].most_common():
            lines.append(f"| {reason} | {count} |")
    else:
        lines.append("*No failures recorded.*")
    lines.append("")

    lines.append("## Individual runs")
    lines.append("")
    lines.append(
        "| task | model | rep | status | steps | duration (s) | tokens |"
        " result file |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for item in results:
        tokens = (
            item["tokens"].get("total_tokens")
            if item.get("tokens")
            else None
        )
        lines.append(
            f"| {item['task']} | {item['model']} | {item.get('repeat', '')} "
            f"| {item['status']} | {item.get('steps')} "
            f"| {item.get('duration_seconds')} | {tokens if tokens is not None else 'n/a'} "
            f"| {item.get('result_file', '')} |"
        )
    lines.append("")
    return "\n".join(lines)


CSV_FIELDS = [
    "task",
    "task_id",
    "difficulty",
    "model",
    "repeat",
    "run_id",
    "status",
    "steps",
    "duration_seconds",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "text_mode",
    "started_at",
    "error",
    "result_file",
]


def csv_rows(results: list[dict]) -> list[dict]:
    rows = []
    for item in results:
        tokens = item.get("tokens") or {}
        rows.append(
            {
                "task": item.get("task"),
                "task_id": item.get("task_id"),
                "difficulty": item.get("difficulty"),
                "model": item.get("model"),
                "repeat": item.get("repeat"),
                "run_id": item.get("run_id"),
                "status": item.get("status"),
                "steps": item.get("steps"),
                "duration_seconds": item.get("duration_seconds"),
                "prompt_tokens": tokens.get("prompt_tokens"),
                "completion_tokens": tokens.get("completion_tokens"),
                "total_tokens": tokens.get("total_tokens"),
                "text_mode": item.get("text_mode"),
                "started_at": item.get("started_at"),
                "error": item.get("error"),
                "result_file": item.get("result_file"),
            }
        )
    return rows


def write_csv(results: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(csv_rows(results))


def build_report(results: list[dict]) -> str:
    """Markdown report text (kept separate from file IO so tests can call it)."""
    return render_markdown(results, summarize(results))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python bench/report.py",
        description="Aggregate benchmark results into results.md and results.csv.",
    )
    parser.add_argument(
        "directory", nargs="?", default=None,
        help=f"results directory (default: {DEFAULT_DIR})",
    )
    parser.add_argument(
        "--out", default=None, help="output directory (default: same as input)"
    )
    args = parser.parse_args(argv)

    directory = Path(args.directory) if args.directory else DEFAULT_DIR
    out_dir = Path(args.out) if args.out else directory

    results = load_results(directory)
    summary = summarize(results)

    markdown = render_markdown(results, summary)
    (out_dir / "results.md").write_text(markdown, encoding="utf-8")
    write_csv(results, out_dir / "results.csv")

    print(f"runs: {summary['runs']}")
    statuses = ", ".join(f"{k}={v}" for k, v in sorted(summary["statuses"].items()))
    print(f"statuses: {statuses}")
    print(f"success rate: {rate(summary['successes'], summary['runs'])}")
    print(f"wrote {(out_dir / 'results.md')} and {(out_dir / 'results.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
