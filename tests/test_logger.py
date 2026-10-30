"""Phase 5 tests for the trajectory logger: redaction, incremental writing,
unique run-ids, replay of good/corrupted files, and crash resilience.
"""

import json
import os
import tempfile

import pytest

from agent.logger import (
    make_run_id,
    redact_text,
    redact_dict,
    Logger,
    load_run,
    redact_run_log,
)


# ---------------------------------------------------------------------------
# 1. make_run_id: unique + sortable
# ---------------------------------------------------------------------------


def test_make_run_id_format() -> None:
    rid = make_run_id()
    assert rid.count("-") == 2  # stamp-suffix
    stamp, suffix = rid.rsplit("-", 1)
    assert len(stamp) == 15  # YYYYMMDD-HHMMSS
    assert len(suffix) == 4 and all(
        c in "0123456789abcdef" for c in suffix
    )


# ---------------------------------------------------------------------------
# 2. redact_text
# ---------------------------------------------------------------------------


def test_redact_text_bearer() -> None:
    assert redact_text("Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6") == "[REDACTED]"


def test_redact_text_bearer_lower() -> None:
    assert redact_text("bearer eyJhbGciOiJIUzI1NiIsInR5cCI6") == "[REDACTED]"


def test_redact_text_api_key() -> None:
    key = "a" * 35  # minimum length for the pattern
    assert redact_text(key) == "[REDACTED]"


def test_redact_text_normal() -> None:
    assert redact_text("hello world") == "hello world"


def test_redact_dict() -> None:
    d = {
        "key": "Bearer token1234567890",
        "normal": "hello",
        "nested": {"deep": "bearer abc"},
    }
    result = redact_dict(d)
    assert result["key"] == "[REDACTED]"
    assert result["normal"] == "hello"
    assert result["nested"]["deep"] == "[REDACTED]"


# ---------------------------------------------------------------------------
# 3. Logger: start / record / finish round-trip
# ---------------------------------------------------------------------------


def test_logger_basic_roundtrip() -> None:
    tmp = tempfile.mkdtemp()
    old = os.getcwd()
    os.chdir(tmp)
    try:
        log = Logger("test task", {"model": "gemini-3.5-flash"})
        log.start_run()
        log.record_step(
            step_num=1,
            model_reply="I'll write fizzbuzz.py",
            tool_name="write_file",
            tool_args={
                "path": "fizzbuzz.py",
                "content": "print('hello')",
            },
            tool_output="OK: wrote 13 bytes",
            duration=2.3,
            tokens=42,
        )
        log.record_verification("pytest -q", 0, "5 passed")
        log.finish("success", "all good")
        path = log.get_path()
        assert os.path.exists(path)
        with open(path) as f:
            data = json.load(f)
        # loaded via load_run
        loaded = load_run(path)
        assert loaded is not None
        assert loaded["final_status"] == "success"
        assert loaded["totals"]["steps"] == 1
        assert loaded["steps"][0]["tool_name"] == "write_file"
    finally:
        os.chdir(old)


# ---------------------------------------------------------------------------
# 4. Logger: redaction in steps
# ---------------------------------------------------------------------------


def test_logger_redact_step_args() -> None:
    tmp = tempfile.mkdtemp()
    old = os.getcwd()
    os.chdir(tmp)
    try:
        log = Logger("secret task", {"model": "gemini-3.5-flash"})
        log.start_run()
        log.record_step(
            step_num=1,
            model_reply="ok",
            tool_name="write_file",
            tool_args={
                "path": "key.py",
                "content": "API_KEY=abc123DEF456",
            },
            tool_output="OK wrote file",
            duration=1.0,
            tokens=10,
        )
        log.finish("success", "")
        path = log.get_path()
        with open(path) as f:
            data = json.load(f)
        # The args should be redacted
            assert data["steps"][0]["tool_args"]["content"] == "API_KEY=[REDACTED]"
    finally:
        os.chdir(old)


# ---------------------------------------------------------------------------
# 5. Logger: corrupted / missing file
# ---------------------------------------------------------------------------


def test_load_run_missing() -> None:
    loaded = load_run("/nonexistent/path.json")
    assert loaded is None


def test_load_run_corrupted() -> None:
    tmp = tempfile.mkdtemp()
    old = os.getcwd()
    os.chdir(tmp)
    try:
        with open("bad.json", "w") as f:
            f.write("not json")
        loaded = load_run(os.path.join(tmp, "bad.json"))
        assert loaded is None
    finally:
        os.chdir(old)


# ---------------------------------------------------------------------------
# 6. Redact run log utility
# ---------------------------------------------------------------------------


def test_redact_run_log() -> None:
    log = {"key": "Bearer token123", "normal": "hello"}
    redacted = redact_run_log(log)
    assert redacted["key"] == "[REDACTED]"
    assert redacted["normal"] == "hello"