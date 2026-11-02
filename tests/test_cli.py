"""Command-line parser tests that do not start Docker or make network calls."""

from agent.cli import build_parser
from agent.display import print_run_plain


def test_replay_last_does_not_require_a_path() -> None:
    args = build_parser().parse_args(["replay", "--last"])

    assert args.command == "replay"
    assert args.run_path is None
    assert args.last is True


def test_plain_replay_uses_current_run_log_fields(capsys) -> None:
    print_run_plain({
        "run_id": "test-run",
        "task": "task",
        "status": "stuck",
        "steps": [{"step_num": 4, "tool_name": "run_bash", "tool_output": "no tests"}],
        "totals": {"steps": 1, "wall_time_s": 12.5, "tokens": 70},
        "verification": {"command": "pytest -q", "passed": False, "exit_code": 5},
    })

    output = capsys.readouterr().out
    assert "Status: stuck" in output
    assert "Steps: 1" in output
    assert "--- Step 4 ---" in output
    assert "pytest -q -> failed (exit code 5)" in output
