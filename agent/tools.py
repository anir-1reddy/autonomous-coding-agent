"""Tools the agent may call. EVERY tool runs inside the Docker sandbox.

Nothing in this module touches the host filesystem. File paths are validated
twice: first with a fast lexical check (pure Python, no Docker needed), then by
resolving the REAL path inside the container via os.path.realpath so symlink
tricks and '..' escapes are caught.
"""

from __future__ import annotations

import json
import posixpath
from typing import Any, Callable

from agent.sandbox import ExecResult, Sandbox, truncate_output

WORKSPACE = "/workspace"
MAX_FILE_BYTES = 1_000_000  # 1 MB ceiling for write_file and str_replace
DEFAULT_OUTPUT_LIMIT = 4_000


class PathError(ValueError):
    """Raised when a path is empty, malformed, or escapes /workspace."""


class FinishedSignal(Exception):
    """Optional signal carrying the agent's finish summary."""

    def __init__(self, summary: str = "") -> None:
        super().__init__(summary)
        self.summary = summary


def validate_path(path: Any, root: str = WORKSPACE) -> str:
    """Lexically normalise `path` under `root` and reject any escape (no Docker).

    Blocks:
      * empty or non-string paths, or paths containing NUL bytes
      * relative paths that climb out with '..' (e.g. '../etc/passwd', 'a/../../b')
      * absolute paths outside `/workspace` (e.g. '/etc/passwd', '/tmp/x')
    Returns the normalised POSIX path inside `/workspace`.
    """
    if not isinstance(path, str) or not path.strip():
        raise PathError("Path must be a non-empty string.")
    if "\x00" in path:
        raise PathError("Path contains invalid NUL byte.")

    clean_root = posixpath.normpath(root)
    raw = path.strip().replace("\\", "/")

    # Reject any '..' segment if it climbs above root after normalisation,
    # and also reject raw leading/escaping traversals clearly.
    joined = raw if raw.startswith("/") else f"{clean_root}/{raw}"
    norm = posixpath.normpath(joined)

    if norm != clean_root and not norm.startswith(clean_root + "/"):
        raise PathError(f"Path escapes {clean_root}: {path!r}")
    return norm


def is_safe_path(path: Any, root: str = WORKSPACE) -> bool:
    """Boolean helper for tests: True iff `validate_path(path, root)` succeeds."""
    try:
        validate_path(path, root)
        return True
    except PathError:
        return False


# Friendly aliases
safe_path = validate_path
normalize_path = validate_path
check_path = validate_path
_validate_path = validate_path


def resolve_path(sandbox: Sandbox, path: Any, root: str = WORKSPACE) -> str:
    """Resolve the REAL path inside the container (catches symlink escapes)."""
    candidate = validate_path(path, root)
    clean_root = posixpath.normpath(root)
    script = (
        "import os, sys\n"
        f"p = {candidate!r}\n"
        f"root = {clean_root!r}\n"
        "real = os.path.realpath(p)\n"
        "if real != root and not real.startswith(root + '/'):\n"
        "    print('ESCAPED:' + real)\n"
        "    sys.exit(2)\n"
        "print('OK:' + real)\n"
    )
    res = sandbox.exec(f"python3 - <<'PY'\n{script}PY", timeout=10)
    for line in (res.output or "").splitlines():
        if line.startswith("OK:"):
            return line[3:].strip()
        if line.startswith("ESCAPED:"):
            raise PathError(
                f"Path {path!r} resolves to {line[8:].strip()!r} outside {clean_root}."
            )
    raise PathError(f"Could not resolve path {path!r} inside sandbox: {res.output}")


# ---------------------------------------------------------------------------
# Pure helpers (unit-testable without Docker)
# ---------------------------------------------------------------------------


def check_file_size(content: str, max_bytes: int = MAX_FILE_BYTES) -> int:
    """Return UTF-8 byte length or raise ValueError if above `max_bytes`."""
    if not isinstance(content, str):
        raise ValueError("File content must be a string.")
    size = len(content.encode("utf-8"))
    if size > max_bytes:
        raise ValueError(
            f"File size {size} bytes exceeds the {max_bytes}-byte (1 MB) limit."
        )
    return size


def apply_str_replace(
    content: str,
    old: str,
    new: str,
    *,
    max_bytes: int = MAX_FILE_BYTES,
) -> str:
    """Replace `old` with `new` in `content` (pure function, no Docker needed).

    Fails with a short, actionable ValueError if:
      * `old` is empty
      * `old` does not appear in `content`
      * `old` appears more than once (ambiguous replacement)
      * original or resulting content exceeds `max_bytes` (1 MB)
    """
    if not isinstance(content, str) or not isinstance(old, str) or not isinstance(new, str):
        raise ValueError("content, old, and new must all be strings.")
    if old == "":
        raise ValueError("old text must not be empty.")
    check_file_size(content, max_bytes=max_bytes)

    count = content.count(old)
    if count == 0:
        raise ValueError("old text not found in file.")
    if count > 1:
        raise ValueError(
            f"old text appears {count} times in file; include more surrounding context so it matches once."
        )

    updated = content.replace(old, new, 1)
    check_file_size(updated, max_bytes=max_bytes)
    return updated


do_str_replace = apply_str_replace
replace_text = apply_str_replace


# ---------------------------------------------------------------------------
# Tool implementations (all execute INSIDE the sandbox container)
# ---------------------------------------------------------------------------


def _run_py(
    sandbox: Sandbox,
    script: str,
    *,
    timeout: float = 30.0,
    input: str | None = None,
) -> ExecResult:
    """Execute a small Python script inside the container via stdin heredoc."""
    cmd = f"python3 - <<'PY'\n{script}\nPY"
    return sandbox.exec(cmd, timeout=timeout, input=input)


def run_bash(
    sandbox: Sandbox,
    command: str,
    timeout: float | None = None,
) -> str:
    """Run a bash command inside `/workspace` in the sandbox container."""
    if not isinstance(command, str) or not command.strip():
        return "ERROR: command must be a non-empty string."
    res = sandbox.exec(command, timeout=timeout)
    return f"exit_code={res.exit_code}\n{res.output}"


def read_file(
    sandbox: Sandbox,
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
    *,
    output_limit: int | None = None,
) -> str:
    """Read a UTF-8 text file inside `/workspace`, optionally slicing 1-based lines."""
    try:
        real_path = resolve_path(sandbox, path)
    except PathError as exc:
        return f"ERROR: {exc}"

    if start_line is not None and int(start_line) < 1:
        return "ERROR: start_line must be >= 1."
    if end_line is not None and int(end_line) < 1:
        return "ERROR: end_line must be >= 1."
    if (
        start_line is not None
        and end_line is not None
        and int(end_line) < int(start_line)
    ):
        return "ERROR: end_line must be >= start_line."

    script = (
        "import os, sys\n"
        f"p = {real_path!r}\n"
        f"start_line = { None if start_line is None else int(start_line) !r}\n"
        f"end_line = { None if end_line is None else int(end_line) !r}\n"
        "if not os.path.exists(p):\n"
        "    print('ERR:file not found: ' + p)\n"
        "    sys.exit(0)\n"
        "if os.path.isdir(p):\n"
        "    print('ERR:path is a directory, not a file: ' + p)\n"
        "    sys.exit(0)\n"
        "with open(p, 'r', encoding='utf-8', errors='replace') as f:\n"
        "    lines = f.readlines()\n"
        "s = 1 if start_line is None else start_line\n"
        "e = len(lines) if end_line is None else end_line\n"
        "selected = ''.join(lines[s - 1 : e])\n"
        "sys.stdout.write('OK\\n' + selected)\n"
    )
    # Run directly via _docker or sandbox.exec; note sandbox.exec already truncates,
    # so we read through sandbox.exec and honour custom output_limit if smaller.
    res = _run_py(sandbox, script)
    raw = res.output or ""
    if raw.startswith("ERR:"):
        return f"ERROR: {raw[4:].strip()}"
    if raw.startswith("OK\n"):
        body = raw[3:]
    elif raw == "OK":
        body = ""
    else:
        return f"ERROR: could not read {path!r}: {raw}"

    limit = output_limit if output_limit is not None else getattr(sandbox, "output_limit", DEFAULT_OUTPUT_LIMIT)
    text, _ = truncate_output(body, limit)
    return text if text else "(empty file)"


def write_file(
    sandbox: Sandbox,
    path: str,
    content: str,
    *,
    max_bytes: int = MAX_FILE_BYTES,
) -> str:
    """Create or overwrite a UTF-8 file inside `/workspace` (max 1 MB)."""
    try:
        size = check_file_size(content, max_bytes=max_bytes)
    except ValueError as exc:
        return f"ERROR: {exc}"

    try:
        # Resolve parent + target inside container so symlinked parent dirs
        # pointing outside /workspace are also caught.
        real_path = resolve_path(sandbox, path)
    except PathError as exc:
        return f"ERROR: {exc}"

    import shlex
    script = (
        "import os, sys\n"
        f"p = {real_path!r}\n"
        f"root = {WORKSPACE!r}\n"
        "parent = os.path.dirname(p) or root\n"
        "os.makedirs(parent, exist_ok=True)\n"
        "real_parent = os.path.realpath(parent)\n"
        "if real_parent != root and not real_parent.startswith(root + '/'):\n"
        "    print('ERR:parent directory escapes ' + root)\n"
        "    sys.exit(0)\n"
        "if os.path.exists(p) and os.path.isdir(p):\n"
        "    print('ERR:path is a directory, not a file: ' + p)\n"
        "    sys.exit(0)\n"
        "data = sys.stdin.read()\n"
        "with open(p, 'w', encoding='utf-8') as f:\n"
        "    f.write(data)\n"
        "print('OK:wrote')\n"
    )
    res = sandbox.exec(f"python3 -c {shlex.quote(script)}", timeout=30.0, input=content)
    out = (res.output or "").strip()
    if out.startswith("ERR:"):
        return f"ERROR: {out[4:].strip()}"
    if out.startswith("OK:"):
        return f"OK: wrote {size} bytes to {real_path}"
    return f"ERROR: could not write {path!r}: {out}"


def str_replace(
    sandbox: Sandbox,
    path: str,
    old: str,
    new: str,
    *,
    max_bytes: int = MAX_FILE_BYTES,
) -> str:
    """Replace an exact, unique `old` block with `new` inside a `/workspace` file."""
    if not isinstance(old, str) or not isinstance(new, str):
        return "ERROR: old and new must be strings."
    if old == "":
        return "ERROR: old text must not be empty."

    try:
        real_path = resolve_path(sandbox, path)
    except PathError as exc:
        return f"ERROR: {exc}"

    payload = json.dumps({"path": real_path, "old": old, "new": new, "max_bytes": max_bytes})
    script = (
        "import json, os, sys\n"
        "req = json.loads(sys.stdin.read())\n"
        "p, old, new, max_b = req['path'], req['old'], req['new'], req['max_bytes']\n"
        "if not os.path.exists(p):\n"
        "    print('ERR:file not found: ' + p); sys.exit(0)\n"
        "if os.path.isdir(p):\n"
        "    print('ERR:path is a directory: ' + p); sys.exit(0)\n"
        "raw_size = os.path.getsize(p)\n"
        "if raw_size > max_b:\n"
        "    print(f'ERR:File size {raw_size} bytes exceeds the {max_b}-byte (1 MB) limit.'); sys.exit(0)\n"
        "with open(p, 'r', encoding='utf-8', errors='replace') as f:\n"
        "    content = f.read()\n"
        "count = content.count(old)\n"
        "if count == 0:\n"
        "    print('ERR:old text not found in file.'); sys.exit(0)\n"
        "if count > 1:\n"
        "    print(f'ERR:old text appears {count} times in file; must be unique.'); sys.exit(0)\n"
        "updated = content.replace(old, new, 1)\n"
        "new_bytes = len(updated.encode('utf-8'))\n"
        "if new_bytes > max_b:\n"
        "    print(f'ERR:File size {new_bytes} bytes exceeds the {max_b}-byte (1 MB) limit.'); sys.exit(0)\n"
        "with open(p, 'w', encoding='utf-8') as f:\n"
        "    f.write(updated)\n"
        "print(f'OK:replaced 1 occurrence in {p} ({new_bytes} bytes)')\n"
    )
    import shlex
    res = sandbox.exec(f"python3 -c {shlex.quote(script)}", timeout=30.0, input=payload)
    out = (res.output or "").strip()
    if out.startswith("ERR:"):
        return f"ERROR: {out[4:].strip()}"
    if out.startswith("OK:"):
        return f"OK: {out[3:].strip()}"
    return f"ERROR: str_replace failed on {path!r}: {out}"


def list_dir(sandbox: Sandbox, path: str = ".") -> str:
    """List entries in a directory under `/workspace` (sorted, dirs suffixed with `/`)."""
    try:
        real_path = resolve_path(sandbox, path if path else ".")
    except PathError as exc:
        return f"ERROR: {exc}"

    script = (
        "import os, sys\n"
        f"p = {real_path!r}\n"
        "if not os.path.exists(p):\n"
        "    print('ERR:directory not found: ' + p); sys.exit(0)\n"
        "if not os.path.isdir(p):\n"
        "    print('ERR:not a directory: ' + p); sys.exit(0)\n"
        "entries = sorted(os.listdir(p))\n"
        "out = []\n"
        "for name in entries:\n"
        "    full = os.path.join(p, name)\n"
        "    suffix = '/' if os.path.isdir(full) else ''\n"
        "    out.append(name + suffix)\n"
        "print('OK\\n' + '\\n'.join(out))\n"
    )
    res = _run_py(sandbox, script, timeout=15.0)
    raw = res.output or ""
    if raw.startswith("ERR:"):
        return f"ERROR: {raw[4:].strip()}"
    if raw.startswith("OK\n"):
        body = raw[3:].strip()
        return body if body else "(empty directory)"
    if raw.strip() == "OK":
        return "(empty directory)"
    return f"ERROR: could not list {path!r}: {raw}"


def run_tests(
    sandbox: Sandbox,
    command: str | None = None,
    timeout: float | None = None,
) -> str:
    """Run pytest (or custom test command) inside `/workspace` and return summary."""
    cmd = (command or "").strip() or "pytest -q"
    limit = 60.0 if timeout is None else float(timeout)
    res = sandbox.exec(cmd, timeout=limit)
    status = "PASSED" if res.exit_code == 0 else f"FAILED (exit_code={res.exit_code})"
    return f"{status}\n{res.output}"


def finish(summary: str = "", **_ignored: Any) -> str:
    """Mark the task as finished from the agent's perspective (triggers verification)."""
    clean = (summary or "").strip() or "Task completed."
    return f"FINISHED: {clean}"


# ---------------------------------------------------------------------------
# Schemas, registry, and dispatcher
# ---------------------------------------------------------------------------

from agent.tool_schemas import (  # noqa: E402
    OPENAI_TOOLS,
    TOOL_DEFINITIONS,
    TOOL_NAMES,
    TOOL_SCHEMAS,
    TOOLS,
    tool_definitions,
)

TOOL_FUNCTIONS: dict[str, Callable[..., str]] = {
    "run_bash": run_bash,
    "read_file": read_file,
    "write_file": write_file,
    "str_replace": str_replace,
    "list_dir": list_dir,
    "run_tests": run_tests,
    "finish": finish,
}


def execute_tool(
    target: Any,
    name: str,
    arguments: dict[str, Any] | str | None = None,
) -> str:
    """Dispatch a single tool call by name and return a model-friendly string.

    `target` can be a `Sandbox` or a `Tools` executor instance (or None for `finish`).
    Never raises on bad model arguments: returns a short `ERROR: ...` message so
    the model can self-correct on the next turn.
    """
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments or "{}")
        except json.JSONDecodeError as exc:
            return f"ERROR: invalid JSON arguments for {name!r}: {exc.msg}"
    elif arguments is None:
        args = {}
    elif isinstance(arguments, dict):
        args = dict(arguments)
    else:
        return f"ERROR: arguments for {name!r} must be a JSON object."

    if not isinstance(args, dict):
        return f"ERROR: arguments for {name!r} must be a JSON object."

    if name not in TOOL_FUNCTIONS:
        return f"ERROR: unknown tool {name!r}. Available tools: {', '.join(TOOL_NAMES)}."

    if name == "finish":
        return finish(str(args.get("summary", "")))

    sandbox = getattr(target, "sandbox", target)
    func = TOOL_FUNCTIONS[name]
    try:
        return func(sandbox, **args)
    except TypeError as exc:
        return f"ERROR: invalid arguments for {name}: {exc}"
    except Exception as exc:
        return f"ERROR: {name} failed: {exc}"


dispatch = execute_tool
run_tool = execute_tool
call_tool = execute_tool


class Tools:
    """Stateful wrapper binding the seven tools to one `Sandbox` instance."""

    def __init__(self, sandbox: Sandbox, output_limit: int = DEFAULT_OUTPUT_LIMIT) -> None:
        self.sandbox = sandbox
        self.output_limit = output_limit
        self.finished: bool = False
        self.finish_summary: str = ""

    def run_bash(self, command: str, timeout: float | None = None) -> str:
        return run_bash(self.sandbox, command, timeout=timeout)

    def read_file(
        self,
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        return read_file(
            self.sandbox,
            path,
            start_line=start_line,
            end_line=end_line,
            output_limit=self.output_limit,
        )

    def write_file(self, path: str, content: str) -> str:
        return write_file(self.sandbox, path, content)

    def str_replace(self, path: str, old: str, new: str) -> str:
        return str_replace(self.sandbox, path, old, new)

    def list_dir(self, path: str = ".") -> str:
        return list_dir(self.sandbox, path)

    def run_tests(
        self, command: str | None = None, timeout: float | None = None
    ) -> str:
        return run_tests(self.sandbox, command=command, timeout=timeout)

    def finish(self, summary: str = "") -> str:
        self.finished = True
        self.finish_summary = (summary or "").strip()
        return finish(self.finish_summary)

    def execute(
        self, name: str, arguments: dict[str, Any] | str | None = None
    ) -> str:
        if name == "finish":
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments or "{}")
                except json.JSONDecodeError as exc:
                    return f"ERROR: invalid JSON arguments for 'finish': {exc.msg}"
            summary = (arguments or {}).get("summary", "") if isinstance(arguments, dict) else ""
            return self.finish(str(summary))
        return execute_tool(self.sandbox, name, arguments)


ToolBox = Tools
ToolExecutor = Tools
ToolKit = Tools
SandboxTools = Tools
