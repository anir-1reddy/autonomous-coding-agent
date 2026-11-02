"""The agent loop: think -> act in the sandbox -> observe -> verify.

One iteration:
  1. ask the LLM for the next action (native tool call, or a ```bash block in
     text mode, for models with unreliable function calling)
  2. run the tool INSIDE the Docker sandbox
  3. append the real output to the conversation
  4. when the model calls finish(), run an independent verification command
     IN THE SAME SANDBOX; only a passing check means success
  5. stop on success, a budget, a repeating failure, or an LLM error

Statuses: success | max_steps | stuck | budget | error
(The CLI adds "interrupted" for Ctrl+C in phase 5.)
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any

from agent.config import LimitsConfig, load_config
from agent.llm import LLMClient, LLMError, LLMReply
from agent.logger import Logger
from agent.prompts import SYSTEM_PROMPT, TEXT_MODE_PROMPT
from agent.sandbox import Sandbox
from agent.tool_schemas import OPENAI_TOOLS
from agent.tools import Tools

# One fenced code block, with or without a language tag.
_CODE_BLOCK = re.compile(r"```([A-Za-z0-9_-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_PYTHON_FILENAME = re.compile(r"#\s*(\S+\.py)\s*")
_EXIT_CODE = re.compile(r"^exit_code=(\d+)", re.MULTILINE)

_LOOP_HINT = (
    "You have repeated the same failing action ({name}) three times in a row. "
    "Stop and try a different approach: read the error carefully, inspect the "
    "file, or change the command."
)


def run_agent(
    sandbox: Sandbox,
    task: str,
    *,
    max_steps: int | None = None,
    check_cmd: str | None = None,
    text_mode: bool = False,
    repo_path: str | None = None,
    hidden_tests_dir: str | None = None,
    limits: LimitsConfig | None = None,
    llm_client: LLMClient | None = None,
    logger: Logger | None = None,
    stop_event: threading.Event | None = None,
) -> str:
    """Run the agent until it is verified, or a budget/loop limit is hit.

    Args:
        sandbox: an already-started sandbox; the caller owns start/stop.
        task: the task in plain English.
        max_steps: overrides limits.max_steps.
        check_cmd: verification command (default "pytest -q").
        text_mode: parse one ```bash block per turn instead of native tool calls.
        repo_path: local folder copied into the run workspace before starting.
        hidden_tests_dir: task's tests_hidden/ folder; staged into the sandbox
            only for the verification command, then removed again.
        limits: budgets; defaults to the validated project config.
        llm_client: injectable client (tests use a scripted fake).

    Returns:
        Final status string. Verification is the only path to "success".
    """
    if llm_client is None:
        config = load_config()
        llm_client = LLMClient(config.llm)
        limits = limits or config.limits
    limits = limits or LimitsConfig()

    steps_limit = max_steps if max_steps is not None else limits.max_steps
    verify_cmd = check_cmd or "pytest -q"

    if repo_path:
        try:
            _copy_repo(Path(repo_path), sandbox.workspace)
        except (OSError, ValueError) as exc:
            print(f"[agent] could not copy repo: {exc}", file=sys.stderr)
            return "error"

    if hidden_tests_dir:
        hidden = Path(hidden_tests_dir)
        if not hidden.is_dir() or not any(hidden.glob("*.py")):
            print(f"[agent] no hidden tests found in {hidden}", file=sys.stderr)
            return "error"

    tools = Tools(sandbox, output_limit=limits.output_limit)
    system_prompt = TEXT_MODE_PROMPT if text_mode else SYSTEM_PROMPT
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Task: {task}"},
    ]

    started = time.monotonic()
    last_failure_key: str | None = None
    failure_streak = 0
    failed_finish_streak = 0

    for step in range(1, steps_limit + 1):
        if stop_event is not None and stop_event.is_set():
            return "interrupted"
        # --- budgets -------------------------------------------------------
        if time.monotonic() - started > limits.max_seconds:
            print("[agent] wall-clock budget exhausted", file=sys.stderr)
            return "budget"
        if llm_client.total_usage.total_tokens > limits.token_budget:
            print("[agent] token budget exhausted", file=sys.stderr)
            return "budget"

        # --- 1. think ------------------------------------------------------
        call_started = time.monotonic()
        try:
            reply = llm_client.chat(
                messages,
                tools=None if text_mode else OPENAI_TOOLS,
            )
        except LLMError as exc:
            print(f"[agent] LLM error: {exc}", file=sys.stderr)
            if logger:
                logger.record_step(
                    step_num=step, tool_output=f"LLM error: {exc}",
                    duration=time.monotonic() - call_started,
                    tokens=llm_client.total_usage.as_dict(),
                    model=getattr(llm_client, "model", ""),
                )
            return "error"

        if stop_event is not None and stop_event.is_set():
            return "interrupted"

        actions = _actions_from_reply(reply, text_mode, messages)
        if not actions:
            if logger:
                logger.record_step(
                    step_num=step, model_reply=reply.content,
                    tool_output="No valid tool action parsed; requested a format correction.",
                    duration=time.monotonic() - call_started,
                    tokens=reply.usage.as_dict(),
                    model=reply.model or getattr(llm_client, "model", ""),
                )
            continue  # the helper already nudged the model to use a tool

        # --- 2. act --------------------------------------------------------
        observations: list[tuple[dict[str, Any], str]] = []
        finish_requested = False
        for action in actions:
            if stop_event is not None and stop_event.is_set():
                return "interrupted"
            output = tools.execute(action["name"], action["arguments"])
            observations.append((action, output))
            if action["name"] == "finish":
                finish_requested = True

        # --- 3. observe ----------------------------------------------------
        for action_index, (action, output) in enumerate(observations):
            messages.append(_observation_message(action, output, text_mode))
            if logger:
                logger.record_step(
                    step_num=step, model_reply=reply.content,
                    tool_name=action["name"], tool_args=action["arguments"],
                    tool_output=output, duration=time.monotonic() - call_started,
                    tokens=reply.usage.as_dict() if action_index == 0 else None,
                    model=reply.model or getattr(llm_client, "model", ""),
                )

        # --- 4. repeating-failure detection --------------------------------
        for action, output in observations:
            if _is_failure(output):
                key = _action_key(action)
                failure_streak = (
                    failure_streak + 1 if key == last_failure_key else 1
                )
                last_failure_key = key
                if failure_streak > limits.repeat_failure_limit:
                    print("[agent] stuck: same failure repeated", file=sys.stderr)
                    return "stuck"
                if failure_streak == limits.repeat_failure_limit:
                    messages.append(
                        {
                            "role": "user",
                            "content": _LOOP_HINT.format(name=action["name"]),
                        }
                    )
            else:
                last_failure_key, failure_streak = None, 0

        if stop_event is not None and stop_event.is_set():
            return "interrupted"

        if not finish_requested:
            failed_finish_streak = 0

        # --- 5. verification gate ------------------------------------------
        if finish_requested:
            passed, output = _verify(
                sandbox, verify_cmd, limits.verify_timeout, hidden_tests_dir
            )
            if logger:
                logger.record_verification(verify_cmd, 0 if passed else 1, output, passed)
            if passed:
                return "success"
            failed_finish_streak += 1
            if failed_finish_streak >= limits.repeat_failure_limit:
                print("[agent] stuck: repeated finish after failed verification", file=sys.stderr)
                return "stuck"
            if "no tests ran" in output.lower() and "pytest" in verify_cmd.lower():
                feedback = (
                    "Verification failed because pytest collected no tests. Add meaningful tests "
                    "for the requested behavior and run pytest again, or produce the requested "
                    "implementation and use a suitable verification command. Do not call finish "
                    "again until verification passes."
                )
            else:
                feedback = (
                    f"Verification failed: `{verify_cmd}` did not pass. "
                    "Fix the problem and call finish again."
                )
            messages.append(
                {
                    "role": "user",
                    "content": f"{feedback}\n\n{output}",
                }
            )

        # --- 6. keep the context bounded -----------------------------------
        messages = _trim_history(messages, limits.max_history_chars)

    return "max_steps"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _actions_from_reply(
    reply: LLMReply,
    text_mode: bool,
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalise one model turn into tool actions, appending the assistant turn.

    Text mode: ordered fenced command/file blocks. Native mode: reply.tool_calls.
    Returns an empty list (and nudges the model) when nothing actionable came back.
    """
    if text_mode:
        messages.append({"role": "assistant", "content": reply.content or ""})
        actions = _text_actions(reply)
        if not actions:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Your last reply had no supported action block. Do not explain or state a plan. "
                        "Reply with one ```bash command block, or a ```python block whose first "
                        "line is a filename comment such as # fizzbuzz.py."
                    ),
                }
            )
            return []
        return actions

    messages.append(reply.as_assistant_message())
    if not reply.tool_calls:
        messages.append(
            {
                "role": "user",
                "content": (
                    "You did not call a tool. Call one of the available tools "
                    "(run_bash, read_file, write_file, str_replace, list_dir, "
                    "run_tests, finish)."
                ),
            }
        )
        return []
    return [
        {"name": call.name, "arguments": call.arguments, "call_id": call.id}
        for call in reply.tool_calls
    ]


def _text_actions(reply: LLMReply) -> list[dict[str, Any]]:
    """Parse ordered bash commands and Python file blocks from text mode."""
    matches = list(_CODE_BLOCK.finditer(reply.content or ""))
    if not matches:
        return []

    actions: list[dict[str, Any]] = []
    for match in matches:
        language = match.group(1).lower()
        body = match.group(2)
        if language in {"", "bash", "sh"}:
            command = body.strip()
            if not command:
                return []
            if command == "echo TASK_COMPLETE":
                name, arguments = "finish", {"summary": "Task complete (text mode)."}
            else:
                name, arguments = "run_bash", {"command": command}
        elif language in {"python", "py"}:
            header, separator, content = body.partition("\n")
            filename = _PYTHON_FILENAME.fullmatch(header.strip())
            if not separator or not filename or not content.strip():
                return []
            name, arguments = "write_file", {
                "path": filename.group(1), "content": content
            }
        else:
            return []
        actions.append({"name": name, "arguments": arguments, "call_id": None})

    return actions


def _observation_message(
    action: dict[str, Any], output: str, text_mode: bool
) -> dict[str, Any]:
    """Tool results go back as a `tool` message with the matching call id."""
    if text_mode or not action.get("call_id"):
        return {"role": "user", "content": f"Output:\n{output}"}
    return {
        "role": "tool",
        "tool_call_id": action["call_id"],
        "content": output,
    }


def _action_key(action: dict[str, Any]) -> str:
    """Stable key for 'same tool + same arguments'."""
    arguments = action.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            pass
    return f"{action.get('name')}:{json.dumps(arguments, sort_keys=True, default=str)}"


def _is_failure(output: str) -> bool:
    """Did this observation represent a failed action?"""
    if output.startswith("ERROR"):
        return True
    match = _EXIT_CODE.match(output)
    if match:
        return int(match.group(1)) != 0
    return output.startswith("FAILED") or "\nFAILED" in output


def _verify(
    sandbox: Sandbox,
    command: str,
    timeout: float,
    hidden_tests_dir: str | None = None,
) -> tuple[bool, str]:
    """Run the independent check inside the SAME sandbox.

    Hidden tests are copied into the workspace just before the command runs and
    removed afterwards in a `finally`, so a failed check never leaves them
    readable for the agent's next step.
    """
    staged = _stage_hidden_tests(sandbox, hidden_tests_dir)
    print(f"\n=== Verification: {command} ===")
    try:
        result = sandbox.exec(command, timeout=timeout)
        print(result.output)
        passed = result.exit_code == 0
    finally:
        for path in staged:
            try:
                path.unlink()
            except OSError:
                pass
    print(f"=== Verification {'PASSED' if passed else 'FAILED'} ===")
    return passed, result.output


def _stage_hidden_tests(
    sandbox: Sandbox, hidden_tests_dir: str | None
) -> list[Path]:
    """Copy hidden test files onto the workspace mount; return host paths."""
    if not hidden_tests_dir:
        return []
    source = Path(hidden_tests_dir)
    staged: list[Path] = []
    for test_file in sorted(source.glob("*.py")):
        if not test_file.is_file():
            continue
        target = Path(sandbox.workspace) / test_file.name
        shutil.copyfile(test_file, target)
        staged.append(target)
    return staged


def _trim_history(
    messages: list[dict[str, Any]], max_chars: int
) -> list[dict[str, Any]]:
    """Drop the oldest turns when the conversation grows too large.

    Keeps the system prompt and the task, drops from the middle, and never
    starts the kept tail with a tool result (that would be invalid without the
    assistant message that requested it).
    """
    if _history_chars(messages) <= max_chars:
        return messages

    note_text = "[older conversation was trimmed to save context]"
    head = messages[:2]
    tail = [m for m in messages[2:] if m.get("content") != note_text]
    while tail and _history_chars(head + tail) > max_chars and len(tail) > 4:
        tail.pop(0)
    while tail and (
        tail[0].get("role") == "tool"
        or (tail[0].get("role") == "assistant" and tail[0].get("tool_calls"))
    ):
        # A tool result without its requesting assistant message is invalid,
        # and an assistant tool call without its result is invalid too, so drop
        # both until the tail starts on a self-contained message.
        tail.pop(0)
    note = {"role": "user", "content": note_text}
    return head + [note] + tail


def _history_chars(messages: list[dict[str, Any]]) -> int:
    """Rough size of the conversation in characters."""
    return sum(len(str(message.get("content") or "")) for message in messages)


def _copy_repo(source: Path, destination: Path) -> None:
    """Copy a local project into the run workspace (the original is never mounted).

    Symlinks are copied as symlinks, so a link inside the project cannot make
    the container read an arbitrary host file.
    """
    source = source.resolve()
    destination = destination.resolve()
    if not source.is_dir():
        raise ValueError(f"not a directory: {source}")
    if source == destination:
        raise ValueError("refusing to copy a directory onto itself")
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source,
        destination,
        dirs_exist_ok=True,
        symlinks=True,
        ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", ".pytest_cache"),
    )
