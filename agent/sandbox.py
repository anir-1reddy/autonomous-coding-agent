"""Docker sandbox: one fresh, hardened container per run.

The agent's code NEVER runs on the host. Every command goes through Docker exec
into a container that:

  * is built from a minimal Python image and runs as the unprivileged user
    "agent" (UID 1000)
  * has no network by default (--network none)
  * has all Linux capabilities dropped and "no-new-privileges", so even a bug in
    the program cannot escalate to root
  * is capped at 512 MB RAM, 1 CPU and 100 processes
  * can only see this run's folder: ./workspace/<run_id> mounted at /workspace

The container is disposable: if the agent breaks it, the next run starts clean.
"""

from __future__ import annotations

import secrets
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from agent.config import SandboxConfig

# How much longer the host waits than the in-container `timeout` command.
HOST_GRACE_SECONDS = 15.0

# Label put on every container we create, so cleanup never touches other
# containers on the machine.
OWNER_LABEL = "agent-sandbox=1"


class SandboxError(RuntimeError):
    """Docker is unavailable, the image is missing, or a container failed."""


class ExecResult(NamedTuple):
    """Result of one command.

    It unpacks like a 2-tuple -- `exit_code, output = result` -- and also carries
    .duration and .truncated for logging.
    """

    exit_code: int
    output: str
    duration: float = 0.0
    truncated: bool = False


def truncate_output(text: str, limit: int = 4_000) -> tuple[str, bool]:
    """Keep the head AND tail of long output, replacing the middle with a marker.

    Keeping the tail matters: Python tracebacks and pytest summaries put the
    actual error at the END of the output.

    Returns:
        (visible_text, was_truncated)
    """
    if limit <= 0 or len(text) <= limit:
        return text, False
    head_len = limit * 2 // 3
    tail_len = limit - head_len
    removed = len(text) - limit
    marker = f"\n...[truncated {removed} chars]...\n"
    return text[:head_len] + marker + text[-tail_len:], True


def new_run_id() -> str:
    """A unique, filesystem- and Docker-safe run id (e.g. 20261028-153012-a1b2)."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{secrets.token_hex(2)}"


class Sandbox:
    """Lifecycle of one sandbox container: start(), exec(), stop()."""

    def __init__(
        self,
        config: SandboxConfig,
        run_id: str | None = None,
        *,
        allow_network: bool | None = None,
        output_limit: int = 4_000,
        docker: str = "docker",
    ) -> None:
        self.config = config
        self.run_id = run_id or new_run_id()
        self.allow_network = (
            config.allow_network if allow_network is None else allow_network
        )
        self.output_limit = output_limit
        self.docker = docker
        self.workspace = (config.workspace_root / self.run_id).resolve()
        self._running = False
        self.restarts = 0

    # -- identity -----------------------------------------------------------

    @property
    def name(self) -> str:
        """Container name, unique per run."""
        return f"{self.config.container_prefix}-{self.run_id}"

    @property
    def running(self) -> bool:
        return self._running

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        """Create the workspace folder and start a fresh container."""
        if self._running:
            return
        self._check_docker_and_image()
        self.workspace.mkdir(parents=True, exist_ok=True)
        self._remove_container()  # belt and braces; names are unique anyway

        result = self._docker(self._run_arguments(), timeout=120)
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise SandboxError(f"docker run failed: {detail}")
        self._running = True
        self._wait_until_running()
        self._assert_workspace_writable()

    def exec(
        self,
        command: str,
        timeout: float | None = None,
        input: str | None = None,
    ) -> ExecResult:
        """Run one shell command inside the container and capture its output.

        Two timeouts protect us:
          1. `timeout` INSIDE the container kills the process even if the Docker
             client is disconnected.
          2. The host-side subprocess timeout is a last resort.
        """
        if not self._running:
            raise SandboxError("Sandbox is not running. Call start() first.")

        limit = 30.0 if timeout is None else float(timeout)
        result = self._run_command(command, limit, input=input)

        # 125 = Docker could not start the command at all (typical after a fork
        # bomb filled the pid table). Nothing ran, so it is safe to restart the
        # container and run the command once more.
        if result.exit_code == 125:
            return self._restart_and_rerun(command, limit, result, input=input)
        # 124/137 = our `timeout` fired or the process was killed. The container is
        # usually fine; only restart if it truly cannot start new processes.
        if result.exit_code in (124, 137) and not self._is_healthy():
            return self._restart_and_note(result)
        return result

    def _run_command(
        self, command: str, limit: float, input: str | None = None
    ) -> ExecResult:
        """The raw docker exec call, with timing and output truncation."""
        started = time.monotonic()
        inner = ["timeout", "--kill-after=2", f"{limit:g}", "bash", "-c", command]
        exec_flags = ["exec", "-i", self.name] if input is not None else ["exec", self.name]
        try:
            proc = self._docker(
                [*exec_flags, *inner],
                input=input,
                timeout=limit + HOST_GRACE_SECONDS,
            )
        except subprocess.TimeoutExpired:
            elapsed = round(time.monotonic() - started, 3)
            return ExecResult(
                exit_code=124,
                output=f"ERROR: command exceeded {limit:g}s and was killed.",
                duration=elapsed,
            )

        elapsed = round(time.monotonic() - started, 3)
        raw = (proc.stdout or "") + (proc.stderr or "")
        text, truncated = truncate_output(raw.strip(), self.output_limit)
        return ExecResult(
            exit_code=proc.returncode,
            output=text or "(no output)",
            duration=elapsed,
            truncated=truncated,
        )

    def stop(self) -> None:
        """Destroy the container. Safe to call twice, even if start() failed."""
        try:
            self._docker(["rm", "-f", self.name], timeout=60)
        except Exception:
            # stop() runs in `finally` blocks; it must never hide the real error
            # or interrupt Ctrl+C (KeyboardInterrupt is not an Exception).
            pass
        finally:
            self._running = False

    def __enter__(self) -> "Sandbox":
        self.start()
        return self

    def __exit__(self, exc_type, exc, traceback) -> bool:
        self.stop()
        return False  # never swallow exceptions

    # -- internals ----------------------------------------------------------

    def _run_arguments(self) -> list[str]:
        """The full `docker run` argument list, with all hardening flags."""
        cfg = self.config
        return [
            "run",
            "-d",
            "--name",
            self.name,
            "--hostname",
            "sandbox",
            "--label",
            OWNER_LABEL,
            "--label",
            f"agent-sandbox-run={self.run_id}",
            "--memory",
            cfg.memory,
            "--memory-swap",
            cfg.memory,  # no swap: memory limit is a hard limit
            "--cpus",
            cfg.cpus,
            "--pids-limit",
            str(cfg.pids_limit),
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--init",  # tiny init process reaps zombies
            "--network",
            "bridge" if self.allow_network else "none",
            "-v",
            f"{self.workspace}:/workspace",
            "-w",
            "/workspace",
            cfg.image,
            "sleep",
            "infinity",
        ]

    def _docker(
        self,
        args: list[str],
        timeout: float = 60,
        input: str | None = None,
    ) -> subprocess.CompletedProcess:
        """Run the docker CLI on the host (never agent-generated code)."""
        try:
            return subprocess.run(
                [self.docker, *args],
                input=input,
                stdin=subprocess.DEVNULL if input is None else None,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except FileNotFoundError as exc:
            raise SandboxError(
                "Docker CLI not found. Install Docker Desktop and reopen the terminal."
            ) from exc

    def _check_docker_and_image(self) -> None:
        """Fail early with a useful message instead of a confusing docker error."""
        server = self._docker(["version", "--format", "{{.Server.Version}}"], timeout=30)
        if server.returncode != 0:
            detail = (server.stderr or server.stdout).strip()
            raise SandboxError(
                "Cannot talk to Docker. Start Docker Desktop and wait until it says "
                f"'Engine running'. Details: {detail}"
            )
        image = self._docker(["image", "inspect", self.config.image], timeout=30)
        if image.returncode != 0:
            raise SandboxError(
                f"Docker image {self.config.image!r} not found. "
                f"Build it once with: docker build -t {self.config.image} ."
            )

    def _wait_until_running(self, attempts: int = 40) -> None:
        """Wait for the container to report Running before executing commands."""
        for _ in range(attempts):
            result = self._docker(
                ["inspect", "-f", "{{.State.Running}}", self.name], timeout=10
            )
            if result.stdout.strip() == "true":
                return
            time.sleep(0.25)
        raise SandboxError(
            f"Container {self.name} did not start. Check: docker logs {self.name}"
        )

    def _assert_workspace_writable(self) -> None:
        """Prove the non-root user can actually write to the mounted workspace.

        On Windows bind mounts are usually world-writable, but if a Docker/WSL
        setting changes that, this gives a clear error instead of every later
        write_file failing mysteriously.
        """
        proc = self._docker(
            [
                "exec",
                self.name,
                "bash",
                "-c",
                "printf ok > .sandbox-write-test && rm -f .sandbox-write-test",
            ],
            timeout=15,
        )
        if proc.returncode != 0:
            detail = ((proc.stdout or "") + (proc.stderr or "")).strip()
            raise SandboxError(
                "The sandbox user cannot write to /workspace. "
                f"Check the bind-mount permissions. Details: {detail}"
            )

    def _is_healthy(self) -> bool:
        """Can the container still start a trivial process?"""
        if not self._running:
            return False
        try:
            proc = self._docker(["exec", self.name, "bash", "-c", "true"], timeout=10)
        except Exception:
            return False
        return proc.returncode == 0

    def _restart_container(self) -> None:
        """Destroy and recreate the container. Files survive (host bind mount)."""
        print(
            "[sandbox] container became unusable (pid/memory/time limit); "
            "restarting it, workspace files are kept",
            file=sys.stderr,
        )
        self.stop()
        self.start()
        self.restarts += 1

    def _restart_and_note(self, result: ExecResult) -> ExecResult:
        """Restart a wedged container and explain it to the model."""
        self._restart_container()
        note = (
            "[sandbox was restarted, only /workspace files persist. "
            "Re-run your command if needed.]"
        )
        return result._replace(output=f"{result.output}\n\n{note}".strip())

    def _restart_and_rerun(
        self,
        command: str,
        limit: float,
        previous: ExecResult,
        input: str | None = None,
    ) -> ExecResult:
        """Restart after docker exec failed to start, then run the command once."""
        self._restart_container()
        note = (
            "[sandbox was restarted, only /workspace files persist. "
            "The command was re-run automatically.]"
        )
        retry = self._run_command(command, limit, input=input)
        return retry._replace(output=f"{note}\n\n{retry.output}".strip())

    def _remove_container(self) -> None:
        """Remove a stale container with the same name, ignoring errors."""
        try:
            self._docker(["rm", "-f", self.name], timeout=60)
        except Exception:
            pass


def cleanup(docker: str = "docker") -> list[str]:
    """Force-remove every leftover container created by this project.

    Only containers carrying our OWNER_LABEL are touched. Returns their ids.
    """
    try:
        listed = subprocess.run(
            [docker, "ps", "-aq", "--filter", f"label={OWNER_LABEL}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except FileNotFoundError as exc:
        raise SandboxError("Docker CLI not found. Is Docker Desktop installed?") from exc

    if listed.returncode != 0:
        detail = (listed.stderr or listed.stdout).strip()
        raise SandboxError(f"Cannot talk to Docker: {detail}")

    ids = listed.stdout.split()
    if not ids:
        return []

    removed = subprocess.run(
        [docker, "rm", "-f", *ids],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if removed.returncode != 0:
        detail = (removed.stderr or removed.stdout).strip()
        raise SandboxError(f"Could not remove containers: {detail}")
    return ids


if __name__ == "__main__":  # tiny manual check: python -m agent.sandbox
    print("removed:", cleanup() or "nothing to remove")
