"""Phase 9: Local web UI for the autonomous coding agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import secrets
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator, Optional
from dataclasses import replace
from urllib.parse import urlsplit
from urllib.request import urlopen

from fastapi import FastAPI, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from agent.config import load_config
from agent.llm import LLMClient
from agent.logger import Logger, redact_dict, redact_text, load_run
from agent.loop import run_agent
from agent.sandbox import Sandbox, new_run_id

_TOKEN: Optional[str] = None
_TOKEN_LOCK = threading.Lock()
ACTIVE_RUN_ID: Optional[str] = None
ACTIVE_RUN_LOCK = threading.Lock()
ACTIVE_SANDBOX: Optional[Sandbox] = None
ACTIVE_STOP_EVENT: Optional[threading.Event] = None
BENCHMARK_LOCK = threading.Lock()
BENCHMARK_STATE = {"running": False, "output": "", "exit_code": None, "started_at": None}
BENCHMARK_PROCESS: Optional[subprocess.Popen] = None
SERVER_PORT = 8000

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
    url_token = request.query_params.get("token")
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
    url = f"http://127.0.0.1:{SERVER_PORT}/?token={_TOKEN}"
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
    global ACTIVE_RUN_ID, ACTIVE_STOP_EVENT
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "Request body must be valid JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "Request body must be a JSON object"}, status_code=400)
    task = body.get("task", "")
    model = body.get("model")
    max_steps = body.get("max_steps")
    check = body.get("check")
    if not isinstance(task, str) or not task.strip():
        return JSONResponse({"detail": "Task is required"}, status_code=400)
    if len(task) > 2000:
        return JSONResponse({"detail": "Task too long (max 2000 characters)"}, status_code=400)
    if model is not None and (not isinstance(model, str) or len(model) > 200):
        return JSONResponse({"detail": "Model must be a string up to 200 characters"}, status_code=400)
    if check is not None and (not isinstance(check, str) or len(check) > 500):
        return JSONResponse({"detail": "Check must be a string up to 500 characters"}, status_code=400)
    try:
        cfg = load_config()
        limits = cfg.limits if max_steps is None else replace(cfg.limits, max_steps=int(max_steps))
    except (ValueError, TypeError, RuntimeError) as exc:
        return JSONResponse({"detail": f"Invalid run settings: {exc}"}, status_code=400)
    with ACTIVE_RUN_LOCK:
        if ACTIVE_RUN_ID is not None:
            return JSONResponse({"detail": "A run is already active"}, status_code=409)
        ACTIVE_RUN_ID = new_run_id()
        run_id = ACTIVE_RUN_ID
        ACTIVE_STOP_EVENT = threading.Event()
        stop_event = ACTIVE_STOP_EVENT
    try:
        _launch_worker(run_id, task.strip(), model, limits.max_steps, check, stop_event)
    except Exception as exc:
        with ACTIVE_RUN_LOCK:
            ACTIVE_RUN_ID = None
            ACTIVE_STOP_EVENT = None
        return JSONResponse({"detail": f"Could not start run: {exc}"}, status_code=500)
    return {"run_id": run_id}


def _launch_worker(run_id, task, model, max_steps, check, stop_event) -> None:
    thread = threading.Thread(
        target=_run_worker,
        args=(run_id, task, model, max_steps, check, stop_event),
        name=f"agent-run-{run_id}",
        daemon=True,
    )
    thread.start()


def _run_worker(run_id, task, model, max_steps, check, stop_event) -> None:
    global ACTIVE_RUN_ID, ACTIVE_SANDBOX, ACTIVE_STOP_EVENT
    status = "error"
    reason = None
    sandbox = None
    logger = None
    try:
        cfg = load_config()
        limits = replace(cfg.limits, max_steps=max_steps)
        llm_config = cfg.llm
        if model:
            remaining = tuple(item for item in llm_config.models if item != model)
            llm_config = replace(llm_config, models=(model, *remaining))
        logger = Logger(
            task,
            {"provider": cfg.profile, "model": llm_config.model},
            runs_dir=RUNS_DIR,
            run_id=run_id,
        )
        logger.start_run(
            task,
            config={"provider": cfg.profile, "model": llm_config.model,
                    "base_url": llm_config.base_url},
            model=llm_config.model,
        )
        sandbox = Sandbox(
            cfg.sandbox,
            run_id=run_id,
            allow_network=bool(cfg.sandbox.allow_network),
            output_limit=limits.output_limit,
        )
        with ACTIVE_RUN_LOCK:
            if ACTIVE_RUN_ID != run_id or stop_event.is_set():
                status = "interrupted"
                return
            ACTIVE_SANDBOX = sandbox
        sandbox.start()
        status = run_agent(
            sandbox,
            task,
            max_steps=max_steps,
            check_cmd=check,
            text_mode=cfg.text_mode,
            limits=limits,
            llm_client=LLMClient(llm_config),
            logger=logger,
            stop_event=stop_event,
        )
    except Exception as exc:
        reason = str(exc)
        status = "interrupted" if stop_event.is_set() else "error"
    finally:
        if sandbox is not None:
            sandbox.stop()
        if logger is not None:
            logger.finish(status, reason)
        with ACTIVE_RUN_LOCK:
            if ACTIVE_RUN_ID == run_id:
                ACTIVE_RUN_ID = None
                ACTIVE_SANDBOX = None
                ACTIVE_STOP_EVENT = None


@app.post("/api/run/{run_id}/stop")
async def post_run_stop(run_id: str):
    err = _validate_run_id(run_id)
    if err:
        return err
    with ACTIVE_RUN_LOCK:
        if ACTIVE_RUN_ID != run_id:
            return JSONResponse({"detail": "Run is not active"}, status_code=409)
        stop_event = ACTIVE_STOP_EVENT
        sandbox = ACTIVE_SANDBOX
        if stop_event is not None:
            stop_event.set()
    if sandbox is not None:
        sandbox.stop()
    return {"status": "stopped"}


@app.get("/api/stream/{run_id}")
async def get_stream(run_id: str, request: Request):
    err = _validate_run_id(run_id)
    if err:
        return err
    async def event_generator() -> AsyncGenerator[str, None]:
        path = RUNS_DIR / f"{run_id}.json"
        sent = 0
        sent_verifications = 0
        while not await request.is_disconnected():
            log = load_run(path) if path.is_file() else None
            if log is not None:
                steps = log.get("steps", [])
                for i, step in enumerate(steps[sent:], sent + 1):
                    event_data = {
                        "type": "step",
                        "step_num": step.get("step_num", i),
                        "model_reply": redact_text(step.get("model_reply")),
                        "tool_name": step.get("tool_name"),
                        "tool_output": redact_text(step.get("tool_output")),
                        "duration": step.get("duration"),
                        "tokens": step.get("tokens"),
                    }
                    yield f"data: {json.dumps(event_data)}\n\n"
                sent = len(steps)
                verifications = log.get("verifications", [])
                for verification in verifications[sent_verifications:]:
                    event_data = {
                        "type": "verification",
                        "command": verification.get("command"),
                        "exit_code": verification.get("exit_code"),
                        "output": redact_text(verification.get("output")),
                        "passed": verification.get("passed"),
                    }
                    yield f"data: {json.dumps(event_data)}\n\n"
                sent_verifications = len(verifications)
                status = log.get("final_status") or log.get("status", "unknown")
                if status != "running":
                    yield f"data: {json.dumps({'type': 'run_finished', 'status': status})}\n\n"
                    return
            with ACTIVE_RUN_LOCK:
                is_active = ACTIVE_RUN_ID == run_id
            if not is_active and log is None:
                yield f"data: {json.dumps({'type': 'run_finished', 'status': 'unknown'})}\n\n"
                return
            await asyncio.sleep(0.25)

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
        result = subprocess.run(
            ["docker", "version", "--format", "{{.Server.Version}}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        docker_available = result.returncode == 0
    except Exception:
        docker_available = False
    ollama_reachable = None
    available_models = list(cfg.llm.models)
    if cfg.profile == "ollama":
        try:
            with urlopen(f"{cfg.llm.base_url.rstrip('/')}/models", timeout=2) as response:
                payload = json.loads(response.read().decode("utf-8"))
            available_models = [item.get("id", "") for item in payload.get("data", [])]
            ollama_reachable = True
        except Exception:
            ollama_reachable = False
    return {
        "ok": True,
        "provider": cfg.profile,
        "model": cfg.llm.model,
        "models": available_models,
        "docker": docker_available,
        "key_set": key_set,
        "ollama_reachable": ollama_reachable,
    }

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
            status = log.get("final_status") or log.get("status", "unknown")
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
                    wall_time = round(datetime.now(timezone.utc).timestamp() - t0, 2)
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
    workspace = WORKSPACE_DIR / run_id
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
    workspace = WORKSPACE_DIR / run_id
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
    if host:
        host_name = urlsplit(f"http://{host}").hostname or ""
        if host_name not in allowlist:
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


@app.get("/api/benchmark")
async def get_benchmark():
    files = []
    if RESULTS_DIR.is_dir():
        for path in sorted(RESULTS_DIR.glob("*.json"), key=lambda item: item.name, reverse=True):
            try:
                stat = path.stat()
                result = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(result, dict) or "task" not in result or "status" not in result:
                    continue
                files.append({
                    "name": path.name,
                    "size": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                    "task": result.get("task"),
                    "difficulty": result.get("difficulty"),
                    "model": result.get("model"),
                    "status": result.get("status"),
                    "duration_seconds": result.get("duration_seconds"),
                    "error": redact_text(result.get("error")),
                })
            except (OSError, json.JSONDecodeError):
                continue
    with BENCHMARK_LOCK:
        state = dict(BENCHMARK_STATE)
    state["output"] = redact_text(state.get("output"))
    return {"files": files, "benchmark": state}


@app.post("/api/benchmark/run")
async def post_benchmark(request: Request):
    global BENCHMARK_PROCESS
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": "Request body must be valid JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"detail": "Request body must be a JSON object"}, status_code=400)
    try:
        limit = int(body.get("limit", 3))
        repeat = int(body.get("repeat", 1))
    except (ValueError, TypeError):
        return JSONResponse({"detail": "Limit and repeat must be integers"}, status_code=400)
    if not 1 <= limit <= 15 or not 1 <= repeat <= 3:
        return JSONResponse({"detail": "Limit must be 1–15 and repeat must be 1–3"}, status_code=400)
    difficulty = body.get("difficulty") or ""
    if difficulty not in {"", "easy", "medium", "bugfix"}:
        return JSONResponse({"detail": "Invalid benchmark difficulty"}, status_code=400)
    model = body.get("model")
    if model is not None and (not isinstance(model, str) or len(model) > 200):
        return JSONResponse({"detail": "Model must be a string up to 200 characters"}, status_code=400)
    try:
        cfg = load_config()
        selected_model = model or cfg.llm.model
        command = [
            sys.executable, "-u", str(PROJECT_ROOT / "bench" / "run_benchmark.py"),
            "--limit", str(limit), "--repeat", str(repeat), "--models", selected_model,
        ]
        if difficulty:
            command.extend(["--difficulty", difficulty])
        if cfg.text_mode:
            command.append("--text-mode")
        with BENCHMARK_LOCK:
            if BENCHMARK_STATE["running"]:
                return JSONResponse({"detail": "A benchmark is already running"}, status_code=409)
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            BENCHMARK_PROCESS = process
            BENCHMARK_STATE.update({
                "running": True,
                "output": "",
                "exit_code": None,
                "started_at": datetime.now(timezone.utc).isoformat(),
                "model": selected_model,
                "limit": limit,
                "repeat": repeat,
                "difficulty": difficulty or "all",
            })
        threading.Thread(target=_collect_benchmark_output, args=(process,), daemon=True).start()
        return {"status": "started", "model": selected_model, "limit": limit}
    except Exception as exc:
        with BENCHMARK_LOCK:
            BENCHMARK_STATE.update({"running": False, "exit_code": -1})
            BENCHMARK_STATE["output"] = redact_text(str(exc))
        return JSONResponse({"detail": f"Could not start benchmark: {exc}"}, status_code=500)


def _collect_benchmark_output(process: subprocess.Popen) -> None:
    global BENCHMARK_PROCESS
    try:
        if process.stdout is not None:
            for line in process.stdout:
                with BENCHMARK_LOCK:
                    BENCHMARK_STATE["output"] = (BENCHMARK_STATE["output"] + line)[-30000:]
        exit_code = process.wait()
    except Exception as exc:
        exit_code = -1
        with BENCHMARK_LOCK:
            BENCHMARK_STATE["output"] = (BENCHMARK_STATE["output"] + f"\n{exc}")[-30000:]
    with BENCHMARK_LOCK:
        BENCHMARK_STATE["running"] = False
        BENCHMARK_STATE["exit_code"] = exit_code
        BENCHMARK_PROCESS = None


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local coding-agent web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost"}:
        parser.error("The web UI may only bind to localhost")
    global SERVER_PORT
    SERVER_PORT = args.port
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
