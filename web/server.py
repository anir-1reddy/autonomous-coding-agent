"""Phase 9: Local web UI for the autonomous coding agent."""

from __future__ import annotations

import json
import os
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from agent.config import load_config, LLMConfig, LimitsConfig
from agent.logger import redact_dict, redact_text, load_run
from agent.sandbox import Sandbox, new_run_id, SandboxError

_TOKEN: Optional[str] = None
_TOKEN_LOCK = threading.Lock()
ACTIVE_RUN_ID: Optional[str] = None
ACTIVE_RUN_LOCK = threading.Lock()

RUN_ID_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{4}$")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "runs"
RESULTS_DIR = PROJECT_ROOT / "results"
WORKSPACE_DIR = PROJECT_ROOT / "workspace"


app = FastAPI(title="Autonomous Coding Agent Web UI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_credentials=False,
    allow_methods=[],
    allow_headers=[],
)


def _check_token(request: Request) -> Optional[Response]:
    global _TOKEN
    url_token = request.query.get("token")
    header_token = request.headers.get("X-Token")
    with _TOKEN_LOCK:
        correct_token = _TOKEN
    token_ok = False
    if url_token and correct_token and url_token == correct_token:
        token_ok = True
    elif correct_token and header_token and secrets.compare_digest(header_token, correct_token):
        token_ok = True
    if not token_ok:
        return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return None


@app.on_event("startup")
async def on_startup() -> None:
    global _TOKEN
    with _TOKEN_LOCK:
        if _TOKEN is not None:
            return
        _TOKEN = secrets.token_urlsafe(32)
    url = f"http://127.0.0.1:8000/?token={_TOKEN}"
    print(f"\n=== Web UI starting ===")
    print(f"Open this URL in your browser: {url}")
    print("Security: the token is in the URL; it will be read and kept in memory.")
    print("Every API call must include it in the X-Token header.")
    print("Only 127.0.0.1 and localhost are allowed as Origin/Host.")
    print("=== End ===\n")


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    origin_err = _check_origin_host(request)
    if origin_err:
        return origin_err
    if request.url.path.startswith("/api/") and request.url.path != "/api/health":
        token_err = _check_token(request)
        if token_err:
            return token_err
    response = await call_next(request)
    return response


@app.post("/api/run")
async def post_run(request: Request):
    global ACTIVE_RUN_ID
    body = await request.json()
    task = body.get("task", "")
    model = body.get("model")
    max_steps = body.get("max_steps")
    check = body.get("check")
    if len(task) > 2000:
        return JSONResponse({"detail": "Task too long (max 2000 characters)"}, status_code=400)
    with ACTIVE_RUN_LOCK:
        if ACTIVE_RUN_ID is not None:
            return JSONResponse({"detail": "A run is already active"}, status_code=409)
        ACTIVE_RUN_ID = new_run_id()
    try:
        cfg = load_config()
        limits = LimitsConfig() if max_steps is None else LimitsConfig(max_steps=max_steps)
        sandbox = Sandbox(
            cfg.sandbox,
            run_id=ACTIVE_RUN_ID,
            allow_network=bool(cfg.sandbox.allow_network),
            output_limit=limits.output_limit,
        )
        sandbox.start()
    except SandboxError as exc:
        with ACTIVE_RUN_LOCK:
            ACTIVE_RUN_ID = None
        return JSONResponse({"detail": f"Sandbox error: {exc}"}, status_code=500)
    import json as _json
    from datetime import datetime, timezone
    try:
        log_path = RUNS_DIR / f"{ACTIVE_RUN_ID}.json"
        log_data = {
            "run_id": ACTIVE_RUN_ID,
            "task": task,
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "finished_at": None,
            "totals": {"steps": 0, "wall_time_s": 0.0, "tokens": 0},
            "models_used": [model or cfg.llm.model or ""] if model else [],
        }
        with open(log_path, "w", encoding="utf-8") as f:
            _json.dump(log_data, f, indent=2)
    except Exception:
        pass
    return {"run_id": ACTIVE_RUN_ID}


@app.post("/api/run/{run_id}/stop")
async def post_run_stop(run_id: str):
    global ACTIVE_RUN_ID
    err = _validate_run_id(run_id)
    if err:
        return err
    with ACTIVE_RUN_LOCK:
        if ACTIVE_RUN_ID != run_id:
            return JSONResponse({"detail": "Run is not active"}, status_code=409)
        ACTIVE_RUN_ID = None
    try:
        container_name = f"agent-sandbox-{run_id}"
        import subprocess
        subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:
        pass
    return {"status": "stopped"}


@app.get("/api/stream/{run_id}")
async def get_stream(run_id: str, request: Request):
    err = _validate_run_id(run_id)
    if err:
        return err
    with ACTIVE_RUN_LOCK:
        is_active = ACTIVE_RUN_ID == run_id

    async def event_generator() -> Generator[str, None, None]:
        path = RUNS_DIR / f"{run_id}.json"
        if path.is_file():
            try:
                log = load_run(path)
                if log is not None:
                    steps = log.get("steps", [])
                    for i, step in enumerate(steps, 1):
                        if await request.is_disconnected():
                            break
                        event_data = {
                            "type": "step",
                            "step_num": step.get("step_num", i),
                            "model_reply": step.get("model_reply"),
                            "tool_name": step.get("tool_name"),
                            "tool_output": step.get("tool_output"),
                            "duration": step.get("duration"),
                            "tokens": step.get("tokens"),
                        }
                        yield f"data: {json.dumps(event_data)}\\n\\n"
                    yield f"data: {json.dumps({'type': 'run_finished', 'status': log.get('final_status', 'unknown')})}\\n\\n"
            except Exception:
                pass
        yield f"data: {json.dumps({'type': 'run_finished', 'status': 'unknown'})}\\n\\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/health")
async def get_health():
    cfg = load_config()
    key_set = False
    try:
        cfg.llm.api_key()
        key_set = True
    except Exception:
        key_set = False
    docker_available = False
    try:
        import subprocess
        result = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        docker_available = result.returncode == 0
    except Exception:
        docker_available = False
    return {"ok": True, "docker": docker_available, "key_set": key_set}

@app.get("/api/runs")
async def get_runs():
    if not RUNS_DIR.is_dir():
        return {"runs": []}
    runs = []
    for path in sorted(RUNS_DIR.glob("*.json"), key=lambda p: p.name):
        try:
            log = load_run(path)
            if log is None:
                continue
            task = (log.get("task") or "")[:120]
            status = log.get("final_status", "unknown")
            steps = log.get("totals", {}).get("steps", 0)
            models = log.get("models_used", [])
            started = log.get("started_at")
            finished = log.get("finished_at")
            wall_time = 0.0
            if started and finished:
                try:
                    t0 = datetime.fromisoformat(started).timestamp()
                    tf = datetime.fromisoformat(finished).timestamp()
                    wall_time = round(tf - t0, 2)
                except ValueError:
                    wall_time = 0.0
            elif started:
                try:
                    t0 = datetime.fromisoformat(started).timestamp()
                    wall_time = round(time.monotonic() - t0, 2)
                except ValueError:
                    wall_time = 0.0
            runs.append(
                {
                    "run_id": log.get("run_id"),
                    "task": task,
                    "status": status,
                    "steps": steps,
                    "time": wall_time,
                    "models_used": models,
                }
            )
        except Exception:
            continue
    return {"runs": runs}

@app.get("/api/runs/{run_id}")
async def get_run(run_id: str, request: Request):
    err = _validate_run_id(run_id)
    if err:
        return err
    path = RUNS_DIR / f"{run_id}.json"
    if not path.is_file():
        return JSONResponse({"detail": "Run not found"}, status_code=404)
    try:
        log = load_run(path)
        if log is None:
            return JSONResponse({"detail": "Run log is corrupted or empty"}, status_code=400)
        log = redact_dict(log)
        return log
    except Exception as e:
        return JSONResponse({"detail": f"Error loading run: {e}"}, status_code=500)

# ---------------------------------------------------------------------------
# GET /api/runs/{run_id}/files – list files in that run's workspace
# ---------------------------------------------------------------------------
@app.get("/api/runs/{run_id}/files")
async def get_run_files(run_id: str, request: Request):
    err = _validate_run_id(run_id)
    if err:
        return err
    workspace = RUNS_DIR / run_id
    if not workspace.is_dir():
        return {"files": []}
    files = []
    try:
        for entry in sorted(workspace.iterdir(), key=lambda e: e.name):
            if not _inside_workspace(workspace, entry):
                continue
            if entry.is_file():
                try:
                    size = entry.stat().st_size
                    if size > 1_000_000:
                        files.append({"name": entry.name, "size": size, "truncated": True})
                    else:
                        files.append({"name": entry.name, "size": size})
                except OSError:
                    pass
    except Exception:
        return {"files": []}
    return {"files": files}

@app.get("/api/runs/{run_id}/files/{path}")
async def get_file(run_id: str, path: str, request: Request):
    err = _validate_run_id(run_id)
    if err:
        return err
    workspace = RUNS_DIR / run_id
    target = (workspace / path).resolve()
    if not _inside_workspace(workspace, target):
        return JSONResponse({"detail": "Path outside workspace"}, status_code=403)
    if not target.is_file():
        return JSONResponse({"detail": "File not found"}, status_code=404)
    try:
        size = target.stat().st_size
    except OSError:
        return JSONResponse({"detail": "Cannot read file size"}, status_code=500)
    if size > 1_000_000:
        return JSONResponse({"detail": "File too large (>1 MB)"}, status_code=413)
    try:
        content = target.read_text(encoding="utf-8", errors="replace")
        content = redact_text(content)
        return {"content": content, "path": str(target), "size": size}
    except Exception as e:
        return JSONResponse({"detail": f"Error reading file: {e}"}, status_code=500)

@app.get("/api/runs/{run_id}")
async def get_run(run_id: str, request: Request):
    err = _validate_run_id(run_id)
    if err:
        return err
    path = RUNS_DIR / f"{run_id}.json"
    if not path.is_file():
        return JSONResponse({"detail": "Run not found"}, status_code=404)
    try:
        log = load_run(path)
        if log is None:
            return JSONResponse({"detail": "Run log is corrupted or empty"}, status_code=400)
        log = redact_dict(log)
        return log
    except Exception as e:
        return JSONResponse({"detail": f"Error loading run: {e}"}, status_code=500)


@app.get("/")
async def get_index():
    html_path = Path(__file__).parent / "index.html"
    if not html_path.exists():
        return JSONResponse({"detail": "UI not built yet"}, status_code=500)
    return FileResponse(html_path)


def _check_origin_host(request: Request) -> Optional[Response]:
    origin = request.headers.get("origin") or request.headers.get("Origin")
    host = request.headers.get("host") or request.headers.get("Host")
    allowlist = {"127.0.0.1", "localhost"}
    if origin:
        try:
            from urllib.parse import urlparse
            parsed = urlparse(origin)
            host_part = parsed.hostname or ""
            if host_part not in allowlist:
                return JSONResponse({"detail": "Forbidden origin"}, status_code=401)
        except Exception:
            return JSONResponse({"detail": "Forbidden origin"}, status_code=401)
    if host and host not in allowlist:
        return JSONResponse({"detail": "Forbidden host"}, status_code=401)
    return None


def _validate_run_id(run_id: str) -> Optional[Response]:
    if not RUN_ID_RE.match(run_id):
        return JSONResponse({"detail": "Invalid run ID format"}, status_code=400)
    return None


def _inside_workspace(workspace: Path, path: Path) -> bool:
    try:
        resolved = path.resolve()
        workspace_resolved = workspace.resolve()
        resolved.relative_to(workspace_resolved)
        return True
    except (ValueError, OSError):
        return False