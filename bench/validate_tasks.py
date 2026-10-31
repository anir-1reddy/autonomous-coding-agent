"""Benchmark task validator: checks that every task in tasks/ is usable.

For EVERY task folder (01-15) the validator:
  1. checks required files exist and the metadata is clean, and
  2. actually runs the hidden pytest tests twice:
       - against reference/solution.py   (must PASS)
       - against starter/ alone          (must FAIL, proving the tests bite)

It never skips a task and never crashes on a broken task: one broken task
becomes one INVALID row with a reason, then validation continues.

Prints one table row per task and exits non-zero when any task is invalid.
Prints "15/15 valid" only when every task is valid.

Usage:  python bench/validate_tasks.py
(Host Python only - no Docker, no network, no API key needed.)
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS_ROOT = ROOT / "tasks"

ALLOWED_JSON_KEYS = {"id", "difficulty", "check", "max_steps"}
DIFFICULTIES = {"easy", "medium", "bugfix"}

PYTEST_ARGS = [
    sys.executable, "-m", "pytest", "-q", "-x", "--tb=line", "-p", "no:cacheprovider",
]
PYTEST_TIMEOUT = 120.0


class TaskInvalid(Exception):
    """Raised by _checks when a task is unusable; the message is the reason."""


def task_ids() -> list[str]:
    """The 15 task directory names in id order (01..123 sequence)."""
    dirs = [
        entry.name
        for entry in TASKS_ROOT.iterdir()
        if entry.is_dir() and entry.name[:2].isdigit()
    ]
    return sorted(dirs)


def run_pytest_in(directory: Path) -> tuple[bool, str]:
    """Run pytest inside `directory`; return (passed, short_output)."""
    proc = subprocess.run(
        PYTEST_ARGS,
        cwd=directory,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=PYTEST_TIMEOUT,
    )
    combined = (proc.stdout or "") + (proc.stderr or "")
    lines = [line.rstrip() for line in combined.splitlines() if line.strip()]
    tail = lines[-4:] if lines else ["(no output)"]
    return proc.returncode == 0, " | ".join(tail)


def _stage(directory: Path, sources: list[tuple[Path, str]]) -> None:
    for source, name in sources:
        shutil.copyfile(source, directory / name)


def _case_reference(folder: Path) -> tuple[bool, str]:
    reference = folder / "reference" / "solution.py"
    if not reference.is_file() or reference.stat().st_size == 0:
        return False, "reference/solution.py missing or empty"
    hidden = sorted(p for p in (folder / "tests_hidden").glob("*.py") if p.is_file())
    if not hidden:
        return False, "tests_hidden/ contains no .py files"
    with tempfile.TemporaryDirectory(prefix="benchref_") as tmp_name:
        tmp = Path(tmp_name)
        _stage(tmp, [(reference, "solution.py")])
        _stage(tmp, [(hidden_file, hidden_file.name) for hidden_file in hidden])
        passed, output = run_pytest_in(tmp)
    return passed, "reference hidden tests pass" if passed else output


def _case_starter(folder: Path, difficulty: str) -> tuple[bool, str]:
    hidden = sorted(p for p in (folder / "tests_hidden").glob("*.py") if p.is_file())
    if not hidden:
        return False, "tests_hidden/ contains no .py files"
    with tempfile.TemporaryDirectory(prefix="benchstart_") as tmp_name:
        tmp = Path(tmp_name)
        _stage(tmp, [(hidden_file, hidden_file.name) for hidden_file in hidden])
        starter = folder / "starter"
        if starter.is_dir():
            for name in sorted(p.name for p in starter.iterdir() if p.is_file()):
                shutil.copyfile(starter / name, tmp / name)
        passed, output = run_pytest_in(tmp)
    if passed:
        return False, "starter alone already PASSES the hidden tests (no bite)"
    return True, "starter hidden tests fail (tests bite)"


def _check_files(folder: Path) -> None:
    if not (folder / "task.md").is_file() or not (folder / "task.md").read_text(
        encoding="utf-8", errors="replace"
    ).strip():
        raise TaskInvalid("task.md missing or empty")
    json_path = folder / "task.json"
    if not json_path.is_file():
        raise TaskInvalid("task.json missing")
    try:
        metadata = json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise TaskInvalid(f"task.json is not valid JSON: {exc}") from exc
    if not isinstance(metadata, dict):
        raise TaskInvalid("task.json must contain a JSON object")
    keys = set(metadata)
    if keys != ALLOWED_JSON_KEYS:
        raise TaskInvalid(
            "task.json keys must be exactly "
            f"{sorted(ALLOWED_JSON_KEYS)}, got {sorted(keys)}"
        )
    raw = json_path.read_text(encoding="utf-8")
    if "def test" in raw:
        raise TaskInvalid("task.json embeds hidden test code (must live only in tests_hidden/)")
    if metadata.get("difficulty") not in DIFFICULTIES:
        raise TaskInvalid(f"difficulty must be one of {sorted(DIFFICULTIES)}")
    if not isinstance(metadata.get("check"), str) or not metadata["check"].strip():
        raise TaskInvalid("check must be a non-empty command string")
    if not isinstance(metadata.get("max_steps"), int) or metadata["max_steps"] < 1:
        raise TaskInvalid("max_steps must be a positive integer")
    if metadata.get("id") != folder.name.split("_")[0]:
        raise TaskInvalid("id must match the numeric prefix of the folder name")
    if metadata["difficulty"] == "bugfix":
        starter = folder / "starter"
        if not starter.is_dir() or not any(p.is_file() for p in starter.iterdir()):
            raise TaskInvalid("bugfix task must ship a non-empty starter/ with buggy code")


def validate_task(task_dir: Path) -> dict:
    """Validate one task folder; returns a result dict (never raises)."""
    row: dict = {"id": task_dir.name, "difficulty": "", "reference": "", "starter": "", "status": "", "reason": ""}
    try:
        _check_files(task_dir)
        metadata = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        row["difficulty"] = metadata["difficulty"]
        reference_ok, reference_note = _case_reference(task_dir)
        row["reference"] = "pass" if reference_ok else "FAIL"
        starter_ok, starter_note = _case_starter(task_dir, metadata["difficulty"])
        row["starter"] = "bites" if starter_ok else "NO-BITE"
        if not reference_ok:
            row["status"] = "INVALID"
            row["reason"] = reference_note
        elif not starter_ok:
            row["status"] = "INVALID"
            row["reason"] = starter_note
        else:
            row["status"] = "VALID"
            row["reason"] = "reference passes, starter fails"
    except TaskInvalid as exc:
        row["status"] = "INVALID"
        row["reason"] = str(exc)
    except subprocess.TimeoutExpired:
        row["status"] = "INVALID"
        row["reason"] = "hidden tests timed out"
    except OSError as exc:
        row["status"] = "INVALID"
        row["reason"] = f"filesystem error: {exc}"
    return row


def validate_all(tasks_root: Path = TASKS_ROOT) -> list[dict]:
    """Validate every task folder; always one row per folder, never skips."""
    folders = sorted(
        entry for entry in tasks_root.iterdir() if entry.is_dir() and entry.name[:2].isdigit()
    )
    rows = [validate_task(entry) for entry in folders]
    if not rows:
        rows.append(
            {
                "id": "(none)",
                "difficulty": "-",
                "reference": "-",
                "starter": "-",
                "status": "INVALID",
                "reason": f"no task folders found in {tasks_root}",
            }
        )
    return rows


def print_report(rows: list[dict]) -> bool:
    print(
        f"{'task':<22} {'diff':<8} {'reference':<10} {'starter':<9} status"
    )
    print("-" * 78)
    invalid = 0
    for row in rows:
        invalid += row["status"] != "VALID"
        print(
            f"{row['id']:<22} {row['difficulty']:<8} {row['reference']:<10} "
            f"{row['starter']:<9} {row['status']:<8} {row['reason']}"
        )
    total = len(rows)
    print("-" * 78)
    if invalid == 0:
        print(f"{total}/{total} valid")
        return True
    print(f"{total - invalid}/{total} valid; {invalid} INVALID (exit 1)")
    return False


def main() -> int:
    rows = validate_all()
    ok = print_report(rows)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
