"""Phase 3 tests: unit tests (no Docker) + Docker-marked integration test."""

from __future__ import annotations

import pytest

from agent.config import load_config
from agent.sandbox import Sandbox, truncate_output
from agent.tools import (
    MAX_FILE_BYTES,
    TOOL_DEFINITIONS,
    TOOL_NAMES,
    PathError,
    Tools,
    apply_str_replace,
    check_file_size,
    execute_tool,
    finish,
    is_safe_path,
    list_dir,
    read_file,
    resolve_path,
    run_bash,
    run_tests,
    str_replace,
    validate_path,
    write_file,
)


# ---------------------------------------------------------------------------
# 1. Path validation (no Docker)
# ---------------------------------------------------------------------------


def test_validate_path_accepts_relative_and_workspace_paths() -> None:
    assert validate_path(".") == "/workspace"
    assert validate_path("foo.py") == "/workspace/foo.py"
    assert validate_path("src/app/main.py") == "/workspace/src/app/main.py"
    assert validate_path("/workspace/src/main.py") == "/workspace/src/main.py"
    assert validate_path("a/b/../c.py") == "/workspace/a/c.py"
    assert is_safe_path("nested/file.txt") is True


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        "   ",
        "..",
        "../etc/passwd",
        "../../secret",
        "a/b/../../../etc/passwd",
        "/etc/passwd",
        "/tmp/evil.sh",
        "/workspace/../etc/passwd",
        "/workspace_other/file.py",
        "bad\x00name.py",
    ],
)
def test_validate_path_rejects_escapes(bad_path: str) -> None:
    assert is_safe_path(bad_path) is False
    with pytest.raises(PathError):
        validate_path(bad_path)


# ---------------------------------------------------------------------------
# 2. Output truncation (no Docker)
# ---------------------------------------------------------------------------


def test_truncate_output_short_text_unchanged() -> None:
    text = "short output"
    out, truncated = truncate_output(text, limit=100)
    assert out == text
    assert truncated is False


def test_truncate_output_keeps_head_and_tail_with_marker() -> None:
    head = "HEAD_" + ("a" * 300)
    middle = "M" * 2000
    tail = ("z" * 300) + "_TAIL"
    full = head + middle + tail

    out, truncated = truncate_output(full, limit=400)
    assert truncated is True
    assert out.startswith("HEAD_")
    assert out.endswith("_TAIL")
    assert "[truncated " in out and " chars]" in out


# ---------------------------------------------------------------------------
# 3. str_replace & 1 MB size limit (no Docker)
# ---------------------------------------------------------------------------


def test_apply_str_replace_success() -> None:
    original = "def add(a, b):\n    return a - b\n"
    updated = apply_str_replace(original, "return a - b", "return a + b")
    assert updated == "def add(a, b):\n    return a + b\n"


def test_apply_str_replace_missing_old_raises() -> None:
    with pytest.raises(ValueError, match="not found"):
        apply_str_replace("hello world\n", "nonexistent", "replacement")


def test_apply_str_replace_ambiguous_old_raises() -> None:
    with pytest.raises(ValueError, match="2 times"):
        apply_str_replace("x = 1\nx = 1\n", "x = 1", "x = 2")


def test_apply_str_replace_empty_old_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        apply_str_replace("hello", "", "world")


def test_file_size_limit_rejects_over_1mb() -> None:
    oversized = "x" * (MAX_FILE_BYTES + 1)
    with pytest.raises(ValueError, match="1 MB"):
        check_file_size(oversized)
    with pytest.raises(ValueError, match="1 MB"):
        apply_str_replace("seed", "seed", oversized)


def test_tool_schemas_and_finish_without_docker() -> None:
    assert len(TOOL_DEFINITIONS) == 7
    assert set(TOOL_NAMES) == {
        "run_bash",
        "read_file",
        "write_file",
        "str_replace",
        "list_dir",
        "run_tests",
        "finish",
    }
    res = execute_tool(None, "finish", {"summary": "all tests green"})
    assert res == "FINISHED: all tests green"
    err = execute_tool(None, "no_such_tool", {})
    assert err.startswith("ERROR: unknown tool")


# ---------------------------------------------------------------------------
# 4. Docker integration test for all seven tools + symlink escape
# ---------------------------------------------------------------------------


@pytest.mark.docker
def test_tools_inside_docker_sandbox() -> None:
    cfg = load_config()
    with Sandbox(cfg.sandbox) as sb:
        toolbox = Tools(sb)

        # write_file + read_file (full & line slice)
        w = toolbox.write_file("calc.py", "def add(a, b):\n    return a - b\n")
        assert w.startswith("OK:")
        assert "return a - b" in toolbox.read_file("calc.py")
        assert toolbox.read_file("calc.py", start_line=2, end_line=2).strip() == "return a - b"

        # str_replace: missing, ambiguous, then valid fix
        assert "ERROR:" in toolbox.str_replace("calc.py", "nope", "x")
        toolbox.write_file("dup.txt", "dup\ndup\n")
        assert "2 times" in toolbox.str_replace("dup.txt", "dup", "one")
        r = toolbox.str_replace("calc.py", "return a - b", "return a + b")
        assert r.startswith("OK:")

        # write a pytest test and run_tests
        toolbox.write_file(
            "test_calc.py",
            "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        )
        test_out = toolbox.run_tests()
        assert test_out.startswith("PASSED")

        # list_dir + run_bash
        listing = toolbox.list_dir(".")
        assert "calc.py" in listing and "test_calc.py" in listing
        bash_out = toolbox.run_bash("python3 -c 'import calc; print(calc.add(10, 20))'")
        assert "exit_code=0" in bash_out and "30" in bash_out

        # Path escapes: '../', absolute path, and in-container symlink trick
        assert toolbox.read_file("../etc/passwd").startswith("ERROR:")
        assert toolbox.read_file("/etc/passwd").startswith("ERROR:")
        toolbox.run_bash("ln -s /etc/passwd /workspace/evil_link")
        symlink_read = toolbox.read_file("evil_link")
        assert symlink_read.startswith("ERROR:")
        with pytest.raises(PathError):
            resolve_path(sb, "evil_link")

        # 1 MB limit enforced on write_file
        big = "a" * (MAX_FILE_BYTES + 10)
        assert toolbox.write_file("huge.txt", big).startswith("ERROR:")

        # finish
        done = toolbox.execute("finish", {"summary": "calc fixed and tested"})
        assert done == "FINISHED: calc fixed and tested"
        assert toolbox.finished is True
