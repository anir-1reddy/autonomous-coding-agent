"""Run logging: crash-safe JSON trajectories with secret redaction.

Each agent run is written to runs/<run_id>.json after EVERY step, so a crash
or Ctrl+C still leaves a usable partial log. The logger must never crash the
agent: any write problem becomes a one-line warning.
"""
from __future__ import annotations

import functools
import json
import os
import re
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

RUNS_DIR = Path("runs")


# ---------------------------------------------------------------------------
# Run ids
# ---------------------------------------------------------------------------
def make_run_id() -> str:
    """Unique, sortable id: timestamp + 4-character random suffix."""
    now = datetime.now(timezone.utc)
    return f"{now:%Y%m%d-%H%M%S}-{secrets.token_hex(2)}"


# ---------------------------------------------------------------------------
# Secret redaction
# ---------------------------------------------------------------------------
# Env vars whose VALUES must never reach a log file.
_KEY_ENV_NAMES = (
    "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
    "GROQ_API_KEY", "OPENROUTER_API_KEY", "NVIDIA_API_KEY",
)
_MIN_SECRET_LEN = 8  # ignore empty/short values so normal words aren't redacted

# Order matters: specific patterns first, the catch-all last.
_PATTERNS = [
    (re.compile(r"(?i)\bbearer\s+\S+"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"), "[REDACTED]"),
    (re.compile(r"\bAQ\.[0-9A-Za-z_\-]{20,}"), "[REDACTED]"),
    (re.compile(r"\bsk-[0-9A-Za-z_\-]{16,}"), "[REDACTED]"),
    (
        re.compile(
            r"(?i)(api[_-]?key|token|secret)(\s*[=:]\s*)['\"]?[A-Za-z0-9._\-]{12,}['\"]?"
        ),
        r"\1\2[REDACTED]",
    ),
    # Catch-all: any unbroken run of 32+ letters/digits/+/= looks like a key.
    # (Side effect: long hex hashes in tool output get redacted too. Harmless.)
    (
        re.compile(r"(?<![A-Za-z0-9+=])[A-Za-z0-9+=]{32,}(?![A-Za-z0-9+=])"),
        "[REDACTED]",
    ),
]


def _secret_values(extra_env_names=()) -> list:
    """Real secret values currently set in the environment, longest first."""
    values = set()
    for name in tuple(_KEY_ENV_NAMES) + tuple(extra_env_names):
        value = os.environ.get(name, "")
        if len(value) >= _MIN_SECRET_LEN:
            values.add(value)
    return sorted(values, key=len, reverse=True)


def redact_text(text: Any, extra_env_names=()) -> Any:
    """Replace secrets in a string with [REDACTED]. Non-strings pass through."""
    if not isinstance(text, str):
        return text
    for value in _secret_values(extra_env_names):
        text = text.replace(value, "[REDACTED]")
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_dict(obj: Any, extra_env_names=()) -> Any:
    """Recursively redact every string inside dicts, lists and tuples."""
    if isinstance(obj, str):
        return redact_text(obj, extra_env_names)
    if isinstance(obj, dict):
        return {k: redact_dict(v, extra_env_names) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_dict(v, extra_env_names) for v in obj]
    if isinstance(obj, tuple):
        return tuple(redact_dict(v, extra_env_names) for v in obj)
    return obj


def redact_run_log(log: Any) -> Any:
    """Return a copy of a loaded run log with all secrets redacted."""
    return redact_dict(log)


# ---------------------------------------------------------------------------
# Loading logs
# ---------------------------------------------------------------------------
class RunLogError(OSError, ValueError):
    """A run log is missing, unreadable or corrupted."""


def load_run_strict(run_path) -> dict:
    """Load a run log, raising RunLogError with a clear message on any problem.

    Use this where you want to show the user a friendly error (e.g. replay).
    """
    path = Path(run_path)
    if not path.is_file():
        raise RunLogError(f"Run log not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise RunLogError(f"Could not read run log {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RunLogError(
            f"Run log {path} is corrupted (invalid JSON): {exc}") from exc
    if not isinstance(data, dict):
        raise RunLogError(
            f"Run log {path} is not a valid run log (expected an object).")
    return data


def load_run(run_path) -> Optional[dict]:
    """Load a run log, or return None if it is missing or corrupted."""
    try:
        return load_run_strict(run_path)
    except RunLogError:
        return None


def find_latest_run(runs_dir=RUNS_DIR) -> Optional[Path]:
    """Newest run file in runs_dir (ids sort by time), or None if there is none."""
    files = sorted(Path(runs_dir).glob("*.json"))
    return files[-1] if files else None


# ---------------------------------------------------------------------------
# Writing logs
# ---------------------------------------------------------------------------
class _JSONWriter:
    """Rewrites one JSON file atomically (temp file + replace). Never raises."""

    def __init__(self, path):
        self.path = Path(path)
        self._warned = False

    def write(self, data: dict) -> bool:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(
                json.dumps(data, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
            os.replace(tmp, self.path)
            return True
        except Exception as exc:  # the logger must never crash the agent
            if not self._warned:
                print(f"[logger] warning: could not write {self.path}: {exc}",
                      file=sys.stderr)
                self._warned = True
            return False


def _safe(fn):
    """Make a Logger method swallow errors (print a one-line warning instead)."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        except Exception as exc:
            print(f"[logger] warning: {fn.__name__} failed: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr)
            return None
    return wrapper


def _token_count(tokens: Any) -> int:
    """Accept an int or a usage dict; return a total token count."""
    try:
        if isinstance(tokens, bool) or tokens is None:
            return 0
        if isinstance(tokens, (int, float)):
            return int(tokens)
        if isinstance(tokens, dict):
            if tokens.get("total_tokens"):
                return int(tokens["total_tokens"])
            return (int(tokens.get("prompt_tokens") or 0)
                    + int(tokens.get("completion_tokens") or 0))
    except (TypeError, ValueError):
        pass
    return 0


def _alias(extra: dict, value: Any, *old_names: str) -> Any:
    """Return `value`, or an older-style keyword argument if value is None."""
    old = [extra.pop(name) for name in old_names if name in extra]
    return value if value is not None else (old[0] if old else None)


class Logger:
    """Collects a run's trajectory and saves it to runs/<run_id>.json."""

    def __init__(self, task: Optional[str] = None, config: Optional[dict] = None,
                 runs_dir=RUNS_DIR, run_id: Optional[str] = None):
        self.runs_dir = Path(runs_dir)
        self.run_id = run_id or make_run_id()
        self.path = self.runs_dir / f"{self.run_id}.json"
        self._writer = _JSONWriter(self.path)
        self._t0 = time.monotonic()
        self.data: dict = {
            "run_id": self.run_id,
            "started_at": None,
            "finished_at": None,
            "task": redact_text(task),
            "config": redact_dict(config or {}),
            "models_used": [],
            "steps": [],
            "verifications": [],
            "verification": None,   # the latest verification attempt
            "status": "running",
            "final_status": "running",
            "reason": None,
            "totals": {"steps": 0, "wall_time_s": 0.0, "tokens": 0},
        }
        self._note_model((config or {}).get("model"))

    def get_path(self) -> Path:
        """Where this run's JSON file is (or will be) saved."""
        return self.path

    def _flush(self) -> None:
        self.data["totals"]["wall_time_s"] = round(time.monotonic() - self._t0, 2)
        self._writer.write(self.data)

    def _note_model(self, model: Optional[str]) -> None:
        if model and model not in self.data["models_used"]:
            self.data["models_used"].append(model)

    @_safe
    def start_run(self, task: Optional[str] = None, config: Optional[dict] = None,
                  model: Optional[str] = None) -> str:
        self._t0 = time.monotonic()
        self.data["started_at"] = datetime.now(timezone.utc).isoformat()
        if task is not None:
            self.data["task"] = redact_text(task)
        if config:
            self.data["config"] = redact_dict(config)
            self._note_model(config.get("model"))
        self._note_model(model)
        self._flush()
        return self.run_id

    @_safe
    def record_step(self, step_num: Optional[int] = None, model_reply: Any = None,
                    tool_name: Any = None, tool_args: Any = None,
                    tool_output: Any = None, duration: Optional[float] = None,
                    tokens: Any = None, hints: Any = None,
                    model: Optional[str] = None, **extra: Any) -> None:
        # Older-style names (step, reply, tool, args, output) still work.
        step_num = _alias(extra, step_num, "step")
        model_reply = _alias(extra, model_reply, "reply")
        tool_name = _alias(extra, tool_name, "tool")
        tool_args = _alias(extra, tool_args, "args")
        tool_output = _alias(extra, tool_output, "output")
        if step_num is None:
            step_num = len(self.data["steps"]) + 1
        self._note_model(model)
        record = {
            "step_num": step_num,
            "model_reply": model_reply,
            "tool_name": tool_name,
            "tool_args": tool_args,
            "tool_output": tool_output,
            "duration": duration,
            "tokens": tokens,
            "hints": hints,
            "model": model,
        }
        record.update(extra)
        self.data["steps"].append(redact_dict(record))
        self.data["totals"]["steps"] = len(self.data["steps"])
        self.data["totals"]["tokens"] += _token_count(tokens)
        self._flush()

    @_safe
    def record_verification(self, command: str, exit_code: Optional[int] = None,
                            output: Any = None,
                            passed: Optional[bool] = None) -> None:
        if passed is None and exit_code is not None:
            passed = exit_code == 0
        entry = redact_dict({
            "command": command,
            "exit_code": exit_code,
            "output": output,
            "passed": passed,
        })
        self.data["verifications"].append(entry)
        self.data["verification"] = entry
        self._flush()

    @_safe
    def finish(self, status: str, reason: Optional[str] = None) -> None:
        self.data["status"] = status
        self.data["final_status"] = status
        self.data["reason"] = redact_text(reason)
        self.data["finished_at"] = datetime.now(timezone.utc).isoformat()
        self._flush()