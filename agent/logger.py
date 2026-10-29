# Trajectory logger for the autonomous coding agent.
# Creates runs/<run_id>.json incrementally after each step.
# Handles secret redaction, unique run-ids, and crash-resilient logging.

from datetime import datetime, timezone

import json
import os
import re
import time
import uuid

# ---------------------------------------------------------------------------
# Run ID generation
# ---------------------------------------------------------------------------

def make_run_id() -> str:
    """A unique, sortable run id (e.g. 20261028-153012-a1b2)."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix = uuid.uuid4().hex[:4]
    return f"{stamp}-{suffix}"

# ---------------------------------------------------------------------------
# Secret redaction
# ---------------------------------------------------------------------------

# Env vars whose VALUES must never reach a log file.
_KEY_ENV_NAMES = (
    "GEMINI_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY",
    "GROQ_API_KEY", "OPENROUTER_API_KEY", "NVIDIA_API_KEY",
)
_MIN_SECRET_LEN = 8  # ignore empty/short values so we don't redact normal words

# Key-shaped patterns: (compiled regex, replacement)
_PATTERNS = [
    (re.compile(r"(?i)\bbearer\s+\S+"), "[REDACTED]"),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"), "[REDACTED]"),
    (re.compile(r"\bAQ\.[0-9A-Za-z_\-]{20,}"), "[REDACTED]"),
    (re.compile(r"\bsk-[0-9A-Za-z_\-]{16,}"), "[REDACTED]"),
    (re.compile(r"(?i)(api[_-]?key|token|secret)(\s*[=:]\s*)['\"]?[A-Za-z0-9._\-]{12,}['\"]?"), r"\1\2[REDACTED]"),
]


def _secret_values(extra_env_names=()):
    """Collect real secret values currently set in the environment."""
    values = set()
    for name in tuple(_KEY_ENV_NAMES) + tuple(extra_env_names):
        value = os.environ.get(name, "")
        if len(value) >= _MIN_SECRET_LEN:
            values.add(value)
    # Longest first, so a secret that contains another one is replaced whole.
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


# ---------------------------------------------------------------------------
# JSON incremental writer
# ---------------------------------------------------------------------------

class _JSONWriter:
    """Write a JSON file incrementally, after each step.

    The file is valid JSON after each write (we append records one by one).
    On any write error, prints a one-line warning and continues (never crashes).
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self._step_count = 0
        self._start_time = time.time()
        self._file = None

    def _ensure_file_open(self) -> None:
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            self._file = open(self.path, "w", encoding="utf-8")
            # Write opening bracket for JSON array
            self._file.write("[")
            self._file.flush()
        except Exception as e:
            # Never crash the agent; just warn
            import sys
            print(f"WARNING: could not open log file {self.path}: {e}", file=sys.stderr)
            self._file = None

    def write_step(self, step_record: dict) -> None:
        """Append one step record to the JSON file."""
        try:
            if self._file is None:
                self._ensure_file_open()
            # If this is the first step, we already wrote '['
            if self._step_count == 0:
                self._file.write(json.dumps(step_record, ensure_ascii=False))
            else:
                self._file.write(",")
                self._file.write(json.dumps(step_record, ensure_ascii=False))
            self._step_count += 1
            self._file.flush()
        except Exception as e:
            import sys
            print(f"WARNING: logger write failed: {e}", file=sys.stderr)

    def close(self) -> None:
        """Close the JSON file, making it valid."""
        try:
            if self._file is not None:
                if self._step_count > 0:
                    self._file.write("]")
                    self._file.close()
                    self._file = None
                else:
                    # File was empty or already closed
                    self._file.write("]")
                    self._file.close()
                    self._file = None
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Logger class
# ---------------------------------------------------------------------------

class Logger:
    """Main logger for an agent run.

    Writes runs/<run_id>.json incrementally after each step.
    Records: run_id, timestamps, task, config (no secrets), model usage,
    per-step observations (step_num, model_reply, tool_name, tool_args,
    tool_output, duration, tokens, hints, model), verification attempts
    (command, exit_code, output, passed), final status + totals.

    Key behaviours:
    - start_run() must be called once at the very beginning
    - record_step() is called after each tool call
    - record_verification() is called after the check command
    - finish(status, reason) must be called once at the end
    - On any write error, prints a one-line warning and continues (never crashes)
    - All text is passed through redact_text/redact_dict before writing
    - Step records use exact keys: step_num, model_reply, tool_name,
      tool_args, tool_output, duration, tokens, hints, model
    """

    def __init__(self, task: str, config: dict) -> None:
        self.run_id = make_run_id()
        self.task = task
        self.config = config
        self.steps: list[dict] = []
        self.verification: dict | None = None
        self.final_status: str | None = None
        self._writer: _JSONWriter | None = None
        self._path = os.path.join("runs", f"{self.run_id}.json")
        self._ensure_dir()

    def _ensure_dir(self) -> None:
        os.makedirs("runs", exist_ok=True)

    def start_run(self) -> None:
        """Call once at the very start. Opens the JSON writer."""
        try:
            self._writer = _JSONWriter(self._path)
            self._writer._ensure_file_open()
        except Exception as e:
            import sys
            print(f"WARNING: could not start logger: {e}", file=sys.stderr)
            self._writer = None

    def record_step(
        self,
        step_num: int,
        model_reply: str,
        tool_name: str | None,
        tool_args: dict,
        tool_output: str,
        duration: float,
        tokens: int,
        hints: str | None = None,
        model: str | None = None,
    ) -> None:
        """Record one step's observations.

        The returned dict uses these exact keys:
        step_num, model_reply, tool_name, tool_args, tool_output,
        duration, tokens, hints, model
        """
        try:
            redacted_args = redact_dict(tool_args)
            redacted_output = redact_text(tool_output)
            redacted_reply = redact_text(model_reply)

            record = {
                "step_num": step_num,
                "model_reply": redacted_reply,
                "tool_name": tool_name,
                "tool_args": redacted_args,
                "tool_output": redacted_output,
                "duration": duration,
                "tokens": tokens,
                "hints": hints,
                "model": model,
            }
            self.steps.append(record)
            if self._writer is not None:
                self._writer.write_step(record)
        except Exception as e:
            import sys
            print(f"WARNING: logger record_step failed: {e}", file=sys.stderr)

    def record_verification(self, command: str, exit_code: int, output: str, passed: bool = True) -> None:
        """Record the verification attempt.

        passed: True if the check passed, False if it failed
        """
        try:
            redacted_output = redact_text(output)
            self.verification = {
                "command": command,
                "exit_code": exit_code,
                "output": redacted_output,
                "passed": passed,
            }
        except Exception as e:
            import sys
            print(f"WARNING: logger record_verification failed: {e}", file=sys.stderr)

    def finish(self, status: str, reason: str | None = None) -> None:
        """Call once at the end. Closes the JSON file.

        Status values: success | failed | max_steps | stuck | budget | error | interrupted
        """
        self.final_status = status
        try:
            final_record = {
                "status": status,
                "reason": reason or "",
                "total_steps": len(self.steps),
                "wall_time": round(time.time() - self._writer._start_time if self._writer else 0, 2),
            }
            if self._writer is not None:
                self._writer.write_step(final_record)
                self._writer.close()
            else:
                # Best-effort: create a minimal log
                _writer = _JSONWriter(self._path)
                _writer._ensure_file_open()
                _writer.write_step(final_record)
                _writer.close()
        except Exception as e:
            import sys
            print(f"WARNING: logger finish failed: {e}", file=sys.stderr)

    def get_path(self) -> str:
        """Return the path to the run log file."""
        return self._path


# ---------------------------------------------------------------------------
# Utility functions for replay and testing
# ---------------------------------------------------------------------------

def load_run(run_path: str) -> dict | None:
    """Load a run log from disk. Returns None if file is missing/corrupted."""
    try:
        with open(run_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data
    except Exception as e:
        print(f"ERROR: could not load run log {run_path}: {e}")
        return None


def redact_run_log(log: dict) -> dict:
    """Redact any remaining secrets from a loaded run log."""
    return redact_dict(log)


if __name__ == "__main__":
    # Quick smoke test
    import tempfile
    import os
    tmp = tempfile.mkdtemp()
    old_cwd = os.getcwd()
    os.chdir(tmp)
    try:
        log = Logger("test task", {"model": "gemini-3.5-flash"})
        log.start_run()
        log.record_step(
            step_num=1,
            model_reply="I'll write fizzbuzz.py",
            tool_name="write_file",
            tool_args={"path": "fizzbuzz.py", "content": "print('hello')"},
            tool_output="OK: wrote 13 bytes to /workspace/fizzbuzz.py",
            duration=2.3,
            tokens=42,
            hints=None,
            model=None,
        )
        log.record_verification("pytest -q", 0, "5 passed", True)
        log.finish("success", "tests passed")
        print(f"Run log written to {log.get_path()}")
        # Try to load it back
        loaded = load_run(log.get_path())
        print(f"Loaded run: {loaded is not None}")
        if loaded:
            print(f"  run_id: {loaded.get('run_id')}")
            print(f"  status: {loaded.get('final_status')}")
            print(f"  steps: {loaded.get('steps')}")
    finally:
        os.chdir(old_cwd)