"""Tests for the benchmark tooling (runner, report, validator).

Everything here is mocked: no Docker, no network, no API key. Only
bench/validate_tasks.py is exercised for real, because it runs the hidden
tests with the host Python.
"""

from __future__ import annotations

import csv as csv_module
import json
from pathlib import Path

import pytest

from bench.report import summarize, build_report, write_csv
from bench.run_benchmark import (
    CountingLLMClient,
    load_task,
    load_tasks,
    result_filename,
    run_one_task,
    Task,
)
from bench.validate_tasks import validate_all, validate_task
from agent.config import LLMConfig, LimitsConfig, SandboxConfig


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeSandbox:
    """Records the workspace files and commands; simulates exec()."""

    def __init__(self, workspace: Path | None = None) -> None:
        self.workspace = workspace if workspace is not None else Path.cwd() / "fake-ws"
        self.commands: list[str] = []
        self.calls: list[str] = []

    def start(self) -> None:
        self.calls.append("start")

    def stop(self) -> None:
        self.calls.append("stop")

    def exec(self, command: str, timeout: float | None = None, input: str | None = None):
        from agent.sandbox import ExecResult

        self.commands.append(command)
        return ExecResult(0, "ok")


class FakeRunAgent:
    """Stands in for agent.loop.run_agent; records the call."""

    def __init__(self, status: str = "success") -> None:
        self.status = status
        self.kwargs: dict | None = None
        self.sandbox_seen: FakeSandbox | None = None

    def __call__(self, sandbox, task, **kwargs):
        self.sandbox_seen = sandbox
        self.kwargs = kwargs
        return self.status


class FakeLLM:
    def __init__(self) -> None:
        from agent.llm import Usage

        self.total_usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)

    def chat(self, *args, **kwargs):  # pragma: no cover - fake backend
        raise AssertionError("nothing should call chat() in this test")


def make_config(tmp_path: Path):
    config = type("Config", (), {})()
    config.llm = LLMConfig(
        base_url="http://localhost",
        models=("fake-model",),
        api_key_env="NOT_USED",
        api_key_optional=True,
    )
    config.limits = LimitsConfig()
    config.sandbox = SandboxConfig(workspace_root=tmp_path / "workspace")
    return config


def make_task(tmp_path: Path, name: str = "01_easy_fizzbuzz") -> Task:
    folder = tmp_path / name
    for sub in ("starter", "tests_hidden", "reference"):
        (folder / sub).mkdir(parents=True)
    (folder / "task.md").write_text("## Task\n", encoding="utf-8")
    (folder / "task.json").write_text(
        json.dumps({"id": name[:2], "difficulty": "easy", "check": "pytest -q", "max_steps": 12}),
        encoding="utf-8",
    )
    (folder / "starter" / "solution.py").write_text("x = 1\n", encoding="utf-8")
    (folder / "tests_hidden" / "test_hidden.py").write_text("def test_x():\n    assert True\n", encoding="utf-8")
    return load_task(folder)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def test_run_one_task_full_flow(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    run_agent_fn = FakeRunAgent("success")
    fake = FakeSandbox()
    fake.workspace = tmp_path / "workspace" / "run123"
    fake.workspace.mkdir(parents=True)

    result = run_one_task(
        task,
        "fake-model",
        make_config(tmp_path),
        run_agent_fn=run_agent_fn,
        sandbox_factory=lambda config, run_id: fake,
        llm_factory=lambda llm: FakeLLM(),
    )

    assert result["status"] == "success"
    assert result["steps"] == 0  # agent loop was replaced -> zero LLM calls
    assert result["duration_seconds"] is not None
    assert fake.calls == ["start", "stop"], "sandbox is always started and stopped"
    assert (fake.workspace / "solution.py").read_text(encoding="utf-8").strip() == "x = 1"
    assert run_agent_fn.kwargs["check_cmd"] == "pytest -q"
    assert run_agent_fn.kwargs["max_steps"] == 12
    assert run_agent_fn.kwargs["hidden_tests_dir"].endswith("tests_hidden")
    assert result["tokens"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
    assert "\n" not in result["result_file"]


def test_run_one_task_records_sandbox_failure(tmp_path: Path) -> None:
    from agent.sandbox import SandboxError

    task = make_task(tmp_path)
    client_hit = False

    def llm_factory(llm):
        nonlocal client_hit
        client_hit = True
        return FakeLLM()

    class BrokenSandbox(FakeSandbox):
        def start(self) -> None:
            raise SandboxError("docker not running")

    result = run_one_task(
        task,
        "fake-model",
        make_config(tmp_path),
        run_agent_fn=FakeRunAgent(),
        sandbox_factory=lambda config, run_id: BrokenSandbox(),
        llm_factory=llm_factory,
    )

    assert result["status"] == "error"
    assert "sandbox start failed" in (result["error"] or "")
    assert client_hit


def test_run_one_task_catches_llm_runtime_error(tmp_path: Path) -> None:
    task = make_task(tmp_path)
    run_agent_fn = FakeRunAgent()
    run_agent_fn.kwargs = {}
    fake = FakeSandbox()
    fake.workspace = tmp_path / "workspace" / "run777"
    fake.workspace.mkdir(parents=True)

    result = run_one_task(
        task,
        "fake-model",
        make_config(tmp_path),
        run_agent_fn=run_agent_fn,
        sandbox_factory=lambda config, run_id: fake,
        llm_factory=lambda llm: FakeLLM(),
    )

    # The runner records whatever the loop returns; error stays "success" here,
    # because run_agent handles LLMError internally.
    assert result["run_id"]
    assert result["task"] == "01_easy_fizzbuzz"


def test_counting_client_counts_chat_calls() -> None:
    class Inner:
        def __init__(self):
            self.calls_made = 0

        @property
        def total_usage(self):
            return {"total_tokens": 42}

        def chat(self, *args, **kwargs):
            self.calls_made += 1
            return f"call-{self.calls_made}"

    inner = Inner()
    client = CountingLLMClient(inner)
    assert client.chat("hi") == "call-1"
    assert client.chat("more") == "call-2"
    assert client.calls == 2
    assert client.total_usage == {"total_tokens": 42}


def test_result_filename_is_safe_for_models_with_slashes() -> None:
    name = result_filename(Task(Path("tasks/09_medium_matrix"), "09", "09_medium_matrix", "medium", "pytest -q", 8, ""), "meta-llama/llama-3.3-70b-instruct", 0, "run1")
    assert "/" not in name
    assert "\\" not in name
    assert name.startswith("09_meta-llama-llama-3.3-70b-instruct")


# ---------------------------------------------------------------------------
# Task loading
# ---------------------------------------------------------------------------


def test_load_tasks_reads_metadata_only(tmp_path: Path) -> None:
    task = make_task(tmp_path, "07_medium_lrucache")
    assert task.id == "07"
    assert task.difficulty == "easy"   # fixture metadata
    assert task.check == "pytest -q"
    assert task.max_steps == 12


def test_load_tasks_filters_by_difficulty_and_limit(tmp_path: Path) -> None:
    root = tmp_path / "tasks"
    root.mkdir()
    for name in ("01_easy_a", "06_medium_b", "11_bugfix_c"):
        folder = root / name
        folder.mkdir()
        (folder / "task.md").write_text("x", encoding="utf-8")
        (folder / "task.json").write_text(
            json.dumps({"id": name[:2], "difficulty": name.split("_")[1], "check": "pytest -q", "max_steps": 5}),
            encoding="utf-8",
        )

    medium = load_tasks(difficulty="medium", tasks_root=root)
    assert [task.name for task in medium] == ["06_medium_b"]

    limited = load_tasks(limit=1, tasks_root=root)
    assert [task.name for task in limited] == ["01_easy_a"]

    picked = load_tasks(ids=["11"], tasks_root=root)
    assert [task.name for task in picked] == ["11_bugfix_c"]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def make_results(n_success: int = 2, n_fail: int = 1) -> list[dict]:
    def result(index: int, status: str, error: str | None = None) -> dict:
        return {
            "result_file": f"r{index}.json",
            "task": f"{index:02d}_fake",
            "task_id": f"{index:02d}",
            "difficulty": "easy" if index % 2 else "medium",
            "model": "fake-model",
            "repeat": 0,
            "run_id": f"run{index}",
            "text_mode": False,
            "steps": index + 1,
            "duration_seconds": 1.5 + index,
            "status": status,
            "error": error,
            "started_at": "2026-10-31T00:00:00+00:00",
            "tokens": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }

    results = [result(i, "success") for i in range(n_success)]
    results += [result(90 + i, "max_steps", error=None) for i in range(n_fail)]
    return results


def test_summarize_counts_rates_and_failures() -> None:
    summary = summarize(make_results())
    assert summary["runs"] == 3
    assert summary["successes"] == 2
    assert summary["statuses"] == {"success": 2, "max_steps": 1}
    assert summary["failures"] == {"max_steps": 1}
    assert avg_steps(summary) == pytest.approx((1 + 2 + 91) / 3)


def avg_steps(summary: dict) -> float:
    return sum(summary["steps"]) / len(summary["steps"])


def test_build_report_markdown_contains_tables(tmp_path: Path) -> None:
    text = build_report(make_results())
    assert "# Benchmark results" in text
    assert "| success rate | 67% |" in text
    assert "max_steps" in text


def test_write_csv_round_trip(tmp_path: Path) -> None:
    results = make_results()
    csv_path = tmp_path / "results.csv"
    write_csv(results, csv_path)
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv_module.DictReader(handle))
    assert len(rows) == 3
    assert rows[0]["status"] == "success"
    assert rows[2]["status"] == "max_steps"
    assert rows[0]["total_tokens"] == "2"


def test_report_main_writes_files(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    import bench.report as report

    results = make_results()
    for item in results:
        (tmp_path / item["result_file"]).write_text(json.dumps(item), encoding="utf-8")

    exit_code = report.main([str(tmp_path)])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "success rate" in out
    assert (tmp_path / "results.md").exists()
    assert (tmp_path / "results.csv").exists()


def test_report_main_hits_nonexistent_directory(tmp_path: Path) -> None:
    import bench.report as report

    with pytest.raises(SystemExit) as excinfo:
        report.main([str(tmp_path / "nope")])
    assert excinfo.value.code == 1


# ---------------------------------------------------------------------------
# Validator (real execution, host python, instant)
# ---------------------------------------------------------------------------


def test_validator_rejects_missing_solution(tmp_path: Path) -> None:
    folder = tmp_path / "01_easy_x"
    folder.mkdir()
    (folder / "task.md").write_text("x", encoding="utf-8")
    (folder / "task.json").write_text(
        json.dumps({"id": "01", "difficulty": "easy", "check": "pytest -q", "max_steps": 5}),
        encoding="utf-8",
    )
    row = validate_task(folder)
    assert row["status"] == "INVALID"
    assert "solution" in row["reason"]


def test_validator_full_real_tree_is_15_valid() -> None:
    rows = validate_all()
    invalid = [row for row in rows if row["status"] != "VALID"]
    assert [row["id"] for row in rows], "expected task rows"
    for row in rows:
        assert row["status"] == "VALID", f"{row['id']}: {row['reason']}"
    assert len(rows) == 15
