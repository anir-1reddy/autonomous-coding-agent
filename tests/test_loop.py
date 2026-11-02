"""Phase 4 tests for the agent loop, driven by a scripted fake LLM.

No network, no API key, no Docker: a FakeLLM returns prepared replies and a
FakeSandbox returns prepared command results. Each test pins one behaviour
from the Phase 4 spec (budgets, loop detection, context trimming, the
verification gate, text mode, restart notes, repo copy, LLM errors).
"""

from __future__ import annotations

import json
from pathlib import Path

from agent.config import LimitsConfig
from agent.llm import LLMError, LLMReply, ToolCall, Usage
from agent.loop import _copy_repo, _text_actions, _trim_history, run_agent
from agent.logger import Logger, load_run
from agent.sandbox import ExecResult


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeLLM:
    """Scripted stand-in for LLMClient: one prepared reply per chat() call."""

    def __init__(self, replies: list[object], total_tokens: int = 0) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict]] = []
        self.tools_seen: list[object] = []
        self.total_usage = Usage(total_tokens=total_tokens, prompt_tokens=total_tokens)

    def chat(self, messages: list[dict], tools: object = None) -> LLMReply:
        self.calls.append([dict(message) for message in messages])
        self.tools_seen.append(tools)
        if not self.replies:
            raise AssertionError("the loop called the LLM more times than scripted")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        assert isinstance(reply, LLMReply)
        self.total_usage.add(reply.usage)
        return reply


class FakeSandbox:
    """Stand-in for Sandbox: records commands and returns scripted results.

    `responses` maps a command to either one ExecResult or a list of them
    (consumed left to right; the last one repeats).
    """

    def __init__(
        self,
        *,
        workspace: Path | None = None,
        responses: dict[str, object] | None = None,
    ) -> None:
        self.workspace = Path(workspace) if workspace else Path.cwd() / "fake-workspace"
        self.responses = dict(responses or {})
        self.commands: list[str] = []

    def exec(self, command: str, timeout: float | None = None, input: str | None = None) -> ExecResult:
        self.commands.append(command)
        scripted = self.responses.get(command)
        if isinstance(scripted, list):
            if len(scripted) > 1:
                scripted = scripted.pop(0)
            else:
                scripted = scripted[0]
        if isinstance(scripted, ExecResult):
            return scripted
        return ExecResult(0, "ok\n")


def finish(summary: str = "done") -> LLMReply:
    return LLMReply(
        content=None,
        tool_calls=[
            ToolCall(id="call-finish", name="finish", arguments=json.dumps({"summary": summary}))
        ],
    )


def bash(command: str, call_id: str = "call-bash") -> LLMReply:
    return LLMReply(
        content=None,
        tool_calls=[
            ToolCall(id=call_id, name="run_bash", arguments=json.dumps({"command": command}))
        ],
    )


def limits(**overrides: object) -> LimitsConfig:
    return LimitsConfig(**overrides)


# ---------------------------------------------------------------------------
# Verification gate
# ---------------------------------------------------------------------------


def test_finish_requires_a_passing_verification() -> None:
    sandbox = FakeSandbox(responses={"pytest -q": ExecResult(0, "3 passed")})
    llm = FakeLLM([finish()])

    status = run_agent(
        sandbox, "do the task", check_cmd="pytest -q", limits=limits(max_steps=3), llm_client=llm
    )

    assert status == "success"


def test_run_logger_captures_steps_and_verification(tmp_path: Path) -> None:
    logger = Logger(
        "logged task", {"provider": "ollama", "model": "fake"},
        runs_dir=tmp_path, run_id="test-run",
    )
    logger.start_run()
    sandbox = FakeSandbox(responses={"pytest -q": ExecResult(0, "1 passed")})
    status = run_agent(
        sandbox,
        "logged task", limits=limits(max_steps=2),
        llm_client=FakeLLM([bash("echo ready"), finish()]), logger=logger,
    )
    logger.finish(status)

    run = load_run(tmp_path / "test-run.json")
    assert status == "success"
    assert run is not None
    assert [step["tool_name"] for step in run["steps"]] == ["run_bash", "finish"]
    assert run["verification"]["passed"] is True
    assert sandbox.commands == ["echo ready", "pytest -q"]


def test_failed_verification_is_fed_back_then_succeeds() -> None:
    sandbox = FakeSandbox(
        responses={"pytest -q": [ExecResult(1, "1 failed"), ExecResult(0, "1 passed")]}
    )
    llm = FakeLLM([finish(), finish()])

    status = run_agent(
        sandbox, "do the task", check_cmd="pytest -q", limits=limits(max_steps=4), llm_client=llm
    )

    assert status == "success"
    assert len(llm.calls) == 2
    second_turn = json.dumps(llm.calls[1])
    assert "Verification failed" in second_turn
    assert "1 failed" in second_turn


def test_finish_alone_is_not_success_when_verification_fails() -> None:
    sandbox = FakeSandbox(responses={"pytest -q": ExecResult(1, "still broken")})
    llm = FakeLLM([finish(), finish()])

    status = run_agent(
        sandbox, "do the task", check_cmd="pytest -q", limits=limits(max_steps=2), llm_client=llm
    )

    assert status == "max_steps"
    assert sandbox.commands == ["pytest -q", "pytest -q"]


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------


def test_max_steps_stops_the_loop() -> None:
    replies = [LLMReply(content="just thinking") for _ in range(3)]
    llm = FakeLLM(replies)

    status = run_agent(sandbox=FakeSandbox(), task="t", limits=limits(max_steps=3), llm_client=llm)

    assert status == "max_steps"
    assert len(llm.calls) == 3


def test_wall_clock_budget_stops_before_any_llm_call() -> None:
    llm = FakeLLM([])
    lim = limits()
    # LimitsConfig validates on construction, so mutate after creating a valid one.
    object.__setattr__(lim, "max_seconds", -1.0)

    status = run_agent(
        sandbox=FakeSandbox(), task="t", limits=lim, llm_client=llm
    )

    assert status == "budget"
    assert llm.calls == []

    assert status == "budget"
    assert llm.calls == []


def test_token_budget_stops_before_any_llm_call() -> None:
    llm = FakeLLM([], total_tokens=5_000)

    status = run_agent(
        sandbox=FakeSandbox(), task="t", limits=limits(token_budget=1_000), llm_client=llm
    )

    assert status == "budget"
    assert llm.calls == []


# ---------------------------------------------------------------------------
# Loop detection
# ---------------------------------------------------------------------------


def test_repeated_failing_action_gets_a_hint_then_stuck() -> None:
    sandbox = FakeSandbox(responses={"false": ExecResult(1, "boom")})
    llm = FakeLLM([bash("false") for _ in range(4)])

    status = run_agent(
        sandbox,
        "t",
        limits=limits(max_steps=10, repeat_failure_limit=3),
        llm_client=llm,
    )

    assert status == "stuck"
    assert len(llm.calls) == 4, "3 failures + the 4th attempt that trips the limit"
    fourth_turn = json.dumps(llm.calls[3])
    assert "three times in a row" in fourth_turn


# ---------------------------------------------------------------------------
# Context trimming
# ---------------------------------------------------------------------------


def test_trim_history_keeps_system_and_task_and_drops_the_middle() -> None:
    messages = [
        {"role": "system", "content": "SYSTEM"},
        {"role": "user", "content": "Task: do it"},
    ]
    for index in range(20):
        messages.append({"role": "user", "content": f"observation-{index}-" + "x" * 50})

    trimmed = _trim_history(messages, 400)

    assert trimmed[0] == {"role": "system", "content": "SYSTEM"}
    assert trimmed[1] == {"role": "user", "content": "Task: do it"}
    assert len(trimmed) < len(messages)
    assert any("trimmed to save context" in str(m.get("content")) for m in trimmed)


def test_trim_history_never_starts_the_kept_tail_with_a_tool_result() -> None:
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Task: t"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
        {"role": "tool", "tool_call_id": "1", "content": "first " + "x" * 200},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "2"}]},
        {"role": "tool", "tool_call_id": "2", "content": "second " + "x" * 200},
    ]

    trimmed = _trim_history(messages, 300)

    assert trimmed[0]["role"] == "system"
    assert trimmed[1]["role"] == "user"
    tail = trimmed[3:]
    assert not tail or tail[0]["role"] != "tool"


# ---------------------------------------------------------------------------
# Text mode
# ---------------------------------------------------------------------------


def test_text_mode_parses_a_bash_block_and_finishes_with_task_complete() -> None:
    sandbox = FakeSandbox(
        responses={"python3 fizzbuzz.py": ExecResult(0, "1 2 fizz\n"), "pytest -q": ExecResult(0, "ok")}
    )
    replies = [
        LLMReply(content="Run it:\n```bash\npython3 fizzbuzz.py\n```"),
        LLMReply(content="```bash\necho TASK_COMPLETE\n```"),
    ]
    llm = FakeLLM(replies)

    status = run_agent(
        sandbox,
        "t",
        check_cmd="pytest -q",
        text_mode=True,
        limits=limits(max_steps=3),
        llm_client=llm,
    )

    assert status == "success"
    assert sandbox.commands == ["python3 fizzbuzz.py", "pytest -q"]
    assert llm.tools_seen == [None, None], "text mode never sends tool schemas"


def test_text_mode_only_finishes_on_standalone_completion_command() -> None:
    combined = LLMReply(
        content='```bash\necho "file content" > app.py\necho TASK_COMPLETE\n```'
    )
    standalone = LLMReply(content="```bash\necho TASK_COMPLETE\n```")

    assert _text_actions(combined) == [{
        "name": "run_bash",
        "arguments": {"command": 'echo "file content" > app.py\necho TASK_COMPLETE'},
        "call_id": None,
    }]
    assert _text_actions(standalone) == [{
        "name": "finish",
        "arguments": {"summary": "Task complete (text mode)."},
        "call_id": None,
    }]


def test_text_mode_python_file_block_becomes_safe_write_file_action() -> None:
    reply = LLMReply(
        content="```python\n# test_fizzbuzz.py\ndef test_it():\n    assert True\n```"
    )

    assert _text_actions(reply) == [{
        "name": "write_file",
        "arguments": {
            "path": "test_fizzbuzz.py", "content": "def test_it():\n    assert True\n"
        },
        "call_id": None,
    }]


def test_text_mode_parses_multiple_ordered_supported_blocks() -> None:
    reply = LLMReply(
        content=(
            "```python\n# fizzbuzz.py\ndef fizzbuzz(n):\n    return []\n```\n\n"
            "```python\n# test_fizzbuzz.py\ndef test_it():\n    assert True\n```\n\n"
            "```bash\npytest -q\n```"
        )
    )

    actions = _text_actions(reply)
    assert [action["name"] for action in actions] == [
        "write_file", "write_file", "run_bash"
    ]
    assert actions[0]["arguments"] == {
        "path": "fizzbuzz.py", "content": "def fizzbuzz(n):\n    return []\n"
    }


def test_text_mode_rejects_python_block_without_filename_header() -> None:
    reply = LLMReply(content="```python\nprint('not a file')\n```")

    assert _text_actions(reply) == []


def test_repeated_finish_after_failed_verification_stops_as_stuck() -> None:
    sandbox = FakeSandbox(responses={"pytest -q": ExecResult(1, "no tests ran")})
    llm = FakeLLM([finish(), finish(), finish(), finish()])

    status = run_agent(
        sandbox, "write tests", limits=limits(max_steps=5, repeat_failure_limit=3),
        llm_client=llm,
    )

    assert status == "stuck"
    assert sandbox.commands == ["pytest -q", "pytest -q", "pytest -q"]


def test_text_mode_nudges_when_no_bash_block_is_returned() -> None:
    llm = FakeLLM(
        [
            LLMReply(content="I am thinking..."),
            LLMReply(content="```bash\necho TASK_COMPLETE\n```"),
        ]
    )
    sandbox = FakeSandbox(responses={"pytest -q": ExecResult(0, "ok")})

    status = run_agent(
        sandbox,
        "t",
        check_cmd="pytest -q",
        text_mode=True,
        limits=limits(max_steps=3),
        llm_client=llm,
    )

    assert status == "success"
    assert "no supported action block" in json.dumps(llm.calls[1])
    assert "filename comment" in json.dumps(llm.calls[1])


# ---------------------------------------------------------------------------
# Sandbox restart note and repo copy
# ---------------------------------------------------------------------------


def test_restart_note_reaches_the_models_next_turn() -> None:
    note = "[sandbox was restarted, only /workspace files persist. Re-run the command.]"
    sandbox = FakeSandbox(
        responses={"make test": ExecResult(0, note), "pytest -q": ExecResult(0, "ok")}
    )
    llm = FakeLLM([bash("make test"), finish()])

    status = run_agent(
        sandbox, "t", check_cmd="pytest -q", limits=limits(max_steps=3), llm_client=llm
    )

    assert status == "success"
    assert note in json.dumps(llm.calls[1])


def test_repo_copy_lands_in_the_workspace_without_git(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / ".git").mkdir(parents=True)
    (source / ".git" / "config").write_text("secret", encoding="utf-8")
    (source / "app.py").write_text("print('hi')\n", encoding="utf-8")
    workspace = tmp_path / "workspace"

    sandbox = FakeSandbox(workspace=workspace, responses={"pytest -q": ExecResult(0, "ok")})
    llm = FakeLLM([finish()])

    status = run_agent(
        sandbox,
        "t",
        check_cmd="pytest -q",
        repo_path=str(source),
        limits=limits(max_steps=3),
        llm_client=llm,
    )

    assert status == "success"
    assert (workspace / "app.py").read_text(encoding="utf-8") == "print('hi')\n"
    assert not (workspace / ".git").exists()


def test_copy_repo_refuses_a_missing_directory(tmp_path: Path) -> None:
    try:
        _copy_repo(tmp_path / "missing", tmp_path / "dest")
    except ValueError as exc:
        assert "not a directory" in str(exc)
    else:  # pragma: no cover - the call must raise
        raise AssertionError("expected ValueError")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_llm_error_returns_error_status() -> None:
    llm = FakeLLM([LLMError("provider is down")])

    status = run_agent(sandbox=FakeSandbox(), task="t", limits=limits(max_steps=3), llm_client=llm)

    assert status == "error"


# ---------------------------------------------------------------------------
# Hidden tests (benchmark hook)
# ---------------------------------------------------------------------------


def _spy_sandbox(tmp_path: Path, responses: dict[str, object], seen: list[bool]):
    """FakeSandbox that records whether the hidden test existed during exec()."""

    class SpySandbox(FakeSandbox):
        def exec(self, command, timeout=None, input=None):
            seen.append((Path(self.workspace) / "test_hidden.py").exists())
            return super().exec(command, timeout=timeout, input=input)

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return SpySandbox(workspace=workspace, responses=responses), workspace


def test_hidden_tests_are_visible_during_check_and_removed_after(tmp_path: Path) -> None:
    hidden_dir = tmp_path / "tests_hidden"
    hidden_dir.mkdir()
    (hidden_dir / "test_hidden.py").write_text(
        "from solution import fizzbuzz\n\ndef test_x():\n    assert fizzbuzz(1) == ['1']\n",
        encoding="utf-8",
    )
    seen: list[bool] = []
    sandbox, workspace = _spy_sandbox(
        tmp_path, {"pytest -q": ExecResult(0, "1 passed")}, seen
    )

    status = run_agent(
        sandbox,
        "t",
        check_cmd="pytest -q",
        hidden_tests_dir=str(hidden_dir),
        limits=limits(max_steps=3),
        llm_client=FakeLLM([finish()]),
    )

    assert status == "success"
    assert seen == [True], "hidden tests must be in /workspace when pytest runs"
    assert not (workspace / "test_hidden.py").exists(), "removed after the check"


def test_hidden_tests_are_removed_even_when_the_check_fails(tmp_path: Path) -> None:
    hidden_dir = tmp_path / "tests_hidden"
    hidden_dir.mkdir()
    (hidden_dir / "test_hidden.py").write_text("def test_x():\n    assert False\n", encoding="utf-8")
    seen: list[bool] = []
    sandbox, workspace = _spy_sandbox(
        tmp_path,
        {"pytest -q": [ExecResult(1, "1 failed"), ExecResult(0, "passed")]},
        seen,
    )

    status = run_agent(
        sandbox,
        "t",
        check_cmd="pytest -q",
        hidden_tests_dir=str(hidden_dir),
        limits=limits(max_steps=4),
        llm_client=FakeLLM([finish(), finish()]),
    )

    assert status == "success"
    assert seen == [True, True], "staged again for the second verification"
    assert not (workspace / "test_hidden.py").exists(), "no hidden tests left behind"


def test_missing_hidden_tests_dir_fails_before_calling_the_llm(tmp_path: Path) -> None:
    llm = FakeLLM([])

    status = run_agent(
        FakeSandbox(),
        "t",
        hidden_tests_dir=str(tmp_path / "does-not-exist"),
        limits=limits(max_steps=3),
        llm_client=llm,
    )

    assert status == "error"
    assert llm.calls == []
    assert not (tmp_path / "does-not-exist").exists()
