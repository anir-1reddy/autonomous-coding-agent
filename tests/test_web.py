"""Web route tests call the ASGI handlers directly with fake external services."""

from __future__ import annotations

import json

import pytest
from starlette.requests import Request

from web import server


@pytest.fixture(autouse=True)
def reset_server_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "_TOKEN", "test-token")
    monkeypatch.setattr(server, "ACTIVE_RUN_ID", None)
    monkeypatch.setattr(server, "ACTIVE_SANDBOX", None)
    monkeypatch.setattr(server, "ACTIVE_STOP_EVENT", None)


def make_request(path="/", method="GET", headers=None, query=b"", body=None) -> Request:
    request_headers = {"host": "127.0.0.1:8000", **(headers or {})}
    raw_headers = [(key.lower().encode(), value.encode()) for key, value in request_headers.items()]
    sent = False

    async def receive():
        nonlocal sent
        if body is not None and not sent:
            sent = True
            return {"type": "http.request", "body": json.dumps(body).encode(), "more_body": False}
        return {"type": "http.disconnect"}

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": method, "scheme": "http", "path": path,
        "raw_path": path.encode(), "query_string": query,
        "headers": raw_headers, "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8000), "root_path": "",
    }
    return Request(scope, receive)


def test_local_host_check_allows_port_and_rejects_other_hosts() -> None:
    assert server._check_origin_host(make_request()) is None
    bad = make_request(headers={"host": "example.com"})
    assert server._check_origin_host(bad).status_code == 401


def test_token_check_returns_401_without_token_and_accepts_header_or_query() -> None:
    assert server._check_token(make_request()) .status_code == 401
    assert server._check_token(make_request(headers={"X-Token": "test-token"})) is None
    assert server._check_token(make_request(query=b"token=test-token")) is None


def test_run_id_validation() -> None:
    assert server._validate_run_id("20261102-000000-abcd") is None
    assert server._validate_run_id("../../secret") is not None
