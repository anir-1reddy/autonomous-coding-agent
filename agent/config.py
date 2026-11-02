"""Load and validate configuration.

Settings flow (highest priority wins):
    1. command-line flags          (added by the CLI in phase 4)
    2. environment variables       (AGENT_* overrides, e.g. AGENT_MAX_STEPS=5)
    3. config.py in the project root (the file you edit by hand)
    4. built-in defaults declared in this file

Security rule: this module never stores an API key. It only stores the *name*
of the environment variable that holds it.
"""

from __future__ import annotations

import importlib.util
import os
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# The project folder (one level above the "agent" package).
PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ConfigError(RuntimeError):
    """Configuration is missing, malformed, or points outside the project."""


# ---------------------------------------------------------------------------
# Typed settings groups
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LLMConfig:
    """Everything needed to talk to one OpenAI-compatible endpoint."""

    base_url: str
    models: tuple[str, ...]
    api_key_env: str
    temperature: float = 0.2
    max_tokens: int | None = None
    request_timeout: float = 120.0
    max_retries: int = 4
    retry_base_delay: float = 2.0
    retry_max_delay: float = 30.0
    min_call_interval: float = 1.0
    api_key_optional: bool = False

    @property
    def model(self) -> str:
        """The primary model (first entry of the fallback list)."""
        return self.models[0] if self.models else ""

    def api_key(self) -> str:
        """Read the key from the environment. Raises a helpful error if absent."""
        key = os.environ.get(self.api_key_env, "").strip()
        if key:
            return key
        if self.api_key_optional:
            return "no-key-needed"  # local servers such as Ollama
        raise ConfigError(
            f"Missing API key: set the environment variable {self.api_key_env} "
            f"(or copy .env.example to .env and fill it in)."
        )

    def public(self) -> dict[str, Any]:
        """A copy that is safe to print, log, or commit (contains no secret)."""
        data = asdict(self)
        data.pop("api_key_optional", None)
        data["models"] = list(self.models)
        return data


@dataclass(frozen=True)
class LimitsConfig:
    """Budgets that stop a runaway or stuck agent."""

    max_steps: int = 20
    max_seconds: float = 600.0
    token_budget: int = 200_000
    exec_timeout: float = 30.0
    output_limit: int = 4_000
    max_history_chars: int = 60_000
    repeat_failure_limit: int = 3
    verify_timeout: float = 120.0

    def __post_init__(self) -> None:
        """Validate limits on construction."""
        if self.max_steps < 1:
            raise ConfigError("max_steps must be at least 1")
        if self.max_seconds <= 0:
            raise ConfigError("max_seconds must be positive")
        if self.token_budget < 1_000:
            raise ConfigError("token_budget must be at least 1000")
        if self.exec_timeout <= 0:
            raise ConfigError("exec_timeout must be positive")
        if self.verify_timeout <= 0:
            raise ConfigError("verify_timeout must be positive")
        if self.output_limit < 200:
            raise ConfigError("output_limit must be at least 200")
        if self.max_history_chars < 4_000:
            raise ConfigError("max_history_chars must be at least 4000")
        if self.repeat_failure_limit < 2:
            raise ConfigError("repeat_failure_limit must be at least 2")


@dataclass(frozen=True)
class SandboxConfig:
    """Docker sandbox settings (used from phase 2 onwards)."""

    image: str = "agent-sandbox"
    workspace_root: Path = PROJECT_ROOT / "workspace"
    runs_root: Path = PROJECT_ROOT / "runs"
    memory: str = "512m"
    cpus: str = "1"
    pids_limit: int = 100
    allow_network: bool = False
    container_prefix: str = "agent-sandbox"


@dataclass(frozen=True)
class Config:
    """The whole validated configuration for one run."""

    profile: str
    llm: LLMConfig
    limits: LimitsConfig
    sandbox: SandboxConfig
    text_mode: bool = False

    def ensure_dirs(self) -> None:
        """Create the workspace and runs folders if they do not exist yet."""
        self.sandbox.workspace_root.mkdir(parents=True, exist_ok=True)
        self.sandbox.runs_root.mkdir(parents=True, exist_ok=True)

    def public(self) -> dict[str, Any]:
        """Safe-to-log view of the config (no secret anywhere)."""
        return {
            "profile": self.profile,
            "llm": self.llm.public(),
            "limits": asdict(self.limits),
            "sandbox": {
                "image": self.sandbox.image,
                "workspace_root": str(self.sandbox.workspace_root),
                "runs_root": str(self.sandbox.runs_root),
                "memory": self.sandbox.memory,
                "cpus": self.sandbox.cpus,
                "pids_limit": self.sandbox.pids_limit,
                "allow_network": self.sandbox.allow_network,
            },
            "text_mode": self.text_mode,
        }


# ---------------------------------------------------------------------------
# Small helpers for reading environment variables
# ---------------------------------------------------------------------------

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a whole number, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    raise ConfigError(f"{name} must be true/false, got {raw!r}")


def _env_optional_int(name: str, default: int | None) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    if raw.lower() in {"none", "null", "off"}:
        return None
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a whole number or 'none', got {raw!r}") from exc


def _model_list(raw: Any) -> tuple[str, ...]:
    """Normalise a model, a comma-separated string, or a list into a clean tuple.

    Order is preserved and duplicates are removed, because order defines the
    fallback priority.
    """
    if not raw:
        return ()
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    cleaned = [str(item).strip() for item in items if str(item).strip()]
    return tuple(dict.fromkeys(cleaned))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _load_user_config() -> types.ModuleType | types.SimpleNamespace:
    """Import the user-editable config.py from the project root.

    We load it by file path so the name "config" cannot clash with any other
    installed package.
    """
    path = PROJECT_ROOT / "config.py"
    if not path.exists():
        return types.SimpleNamespace()  # built-in defaults only
    spec = importlib.util.spec_from_file_location("agent_user_config", path)
    if spec is None or spec.loader is None:  # pragma: no cover - broken install
        raise ConfigError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # a syntax error in config.py is a real problem
        raise ConfigError(f"config.py is invalid: {exc}") from exc
    return module


def _inside(path: Path, root: Path) -> bool:
    """True if path is root or lives below it."""
    return path == root or root in path.parents


def load_config(*, use_dotenv: bool = True) -> Config:
    """Build a validated Config from config.py + the environment.

    Set use_dotenv=False in unit tests so a developer's .env cannot leak in.
    """
    if use_dotenv:
        # override=False: real environment variables win over .env values.
        load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

    user = _load_user_config()

    # --- profile selection -------------------------------------------------
    profile_name = _env_str(
        "AGENT_PROFILE", str(getattr(user, "ACTIVE_PROFILE", "gemini"))
    )
    profiles: dict[str, dict[str, Any]] = dict(getattr(user, "PROFILES", {}))
    if profile_name not in profiles:
        known = ", ".join(sorted(profiles)) or "(none defined)"
        raise ConfigError(
            f"Unknown profile {profile_name!r}. Known profiles: {known}. "
            f"Edit config.py or set AGENT_PROFILE."
        )
    profile = dict(profiles[profile_name])

    # --- LLM settings ------------------------------------------------------
    llm_defaults = dict(getattr(user, "LLM", {}))
    for key in (
        "temperature", "max_tokens", "request_timeout", "max_retries",
        "retry_base_delay", "retry_max_delay", "min_call_interval",
    ):
        if key in profile:
            llm_defaults[key] = profile[key]
    # Priority: env override > config.py MODEL > profile fallback list.
    raw_models = (
        os.environ.get("AGENT_MODEL", "").strip()
        or getattr(user, "MODEL", None)
        or profile.get("models")
        or profile.get("model")
    )
    models = _model_list(raw_models)
    llm = LLMConfig(
        base_url=_env_str("AGENT_BASE_URL", str(profile.get("base_url", ""))),
        models=models,
        api_key_env=_env_str("AGENT_API_KEY_ENV", str(profile.get("api_key_env", ""))),
        temperature=_env_float(
            "AGENT_TEMPERATURE", float(llm_defaults.get("temperature", 0.2))
        ),
        max_tokens=_env_optional_int(
            "AGENT_MAX_TOKENS", llm_defaults.get("max_tokens")
        ),
        request_timeout=_env_float(
            "AGENT_REQUEST_TIMEOUT", float(llm_defaults.get("request_timeout", 120.0))
        ),
        max_retries=_env_int(
            "AGENT_MAX_RETRIES", int(llm_defaults.get("max_retries", 4))
        ),
        retry_base_delay=_env_float(
            "AGENT_RETRY_BASE_DELAY", float(llm_defaults.get("retry_base_delay", 2.0))
        ),
        retry_max_delay=_env_float(
            "AGENT_RETRY_MAX_DELAY", float(llm_defaults.get("retry_max_delay", 30.0))
        ),
        min_call_interval=_env_float(
            "AGENT_MIN_CALL_INTERVAL", float(llm_defaults.get("min_call_interval", 1.0))
        ),
        api_key_optional=bool(profile.get("api_key_optional", False)),
    )

    # --- limits ------------------------------------------------------------
    limit_defaults = dict(getattr(user, "LIMITS", {}))
    limit_defaults.update(profile.get("limits", {}))
    limits = LimitsConfig(
        max_steps=_env_int("AGENT_MAX_STEPS", int(limit_defaults.get("max_steps", 20))),
        max_seconds=_env_float(
            "AGENT_MAX_SECONDS", float(limit_defaults.get("max_seconds", 600.0))
        ),
        token_budget=_env_int(
            "AGENT_TOKEN_BUDGET", int(limit_defaults.get("token_budget", 200_000))
        ),
        exec_timeout=_env_float(
            "AGENT_EXEC_TIMEOUT", float(limit_defaults.get("exec_timeout", 30.0))
        ),
        output_limit=_env_int(
            "AGENT_OUTPUT_LIMIT", int(limit_defaults.get("output_limit", 4_000))
        ),
        max_history_chars=_env_int(
            "AGENT_MAX_HISTORY_CHARS",
            int(limit_defaults.get("max_history_chars", 60_000)),
        ),
        repeat_failure_limit=_env_int(
            "AGENT_REPEAT_FAILURE_LIMIT",
            int(limit_defaults.get("repeat_failure_limit", 3)),
        ),
        verify_timeout=_env_float(
            "AGENT_VERIFY_TIMEOUT", float(limit_defaults.get("verify_timeout", 120.0))
        ),
    )

    # --- sandbox -----------------------------------------------------------
    sandbox_defaults = dict(getattr(user, "SANDBOX", {}))
    sandbox = SandboxConfig(
        image=_env_str("AGENT_IMAGE", str(sandbox_defaults.get("image", "agent-sandbox"))),
        workspace_root=Path(
            _env_str(
                "AGENT_WORKSPACE_ROOT",
                str(sandbox_defaults.get("workspace_root", PROJECT_ROOT / "workspace")),
            )
        ).resolve(),
        runs_root=Path(
            _env_str(
                "AGENT_RUNS_ROOT",
                str(sandbox_defaults.get("runs_root", PROJECT_ROOT / "runs")),
            )
        ).resolve(),
        memory=_env_str("AGENT_MEMORY", str(sandbox_defaults.get("memory", "512m"))),
        cpus=_env_str("AGENT_CPUS", str(sandbox_defaults.get("cpus", "1"))),
        pids_limit=_env_int(
            "AGENT_PIDS_LIMIT", int(sandbox_defaults.get("pids_limit", 100))
        ),
        allow_network=_env_bool(
            "AGENT_ALLOW_NETWORK", bool(sandbox_defaults.get("allow_network", False))
        ),
        container_prefix=_env_str("AGENT_CONTAINER_PREFIX", "agent-sandbox"),
    )

    text_mode = _env_bool(
        "AGENT_TEXT_MODE",
        bool(profile.get("text_mode", getattr(user, "TEXT_MODE", False))),
    )

    config = Config(
        profile=profile_name,
        llm=llm,
        limits=limits,
        sandbox=sandbox,
        text_mode=text_mode,
    )
    _validate(config)
    return config


def _validate(config: Config) -> None:
    """Fail fast with a clear message instead of failing deep inside a run."""
    llm = config.llm
    limits = config.limits

    if not llm.models:
        raise ConfigError("No model configured. Set MODEL in config.py or AGENT_MODEL.")
    if not llm.base_url.startswith(("http://", "https://")):
        raise ConfigError(f"base_url must start with http:// or https://: {llm.base_url!r}")
    if not llm.api_key_env:
        raise ConfigError("No api_key_env configured. Set it in config.py.")
    if llm.max_retries < 0:
        raise ConfigError("max_retries cannot be negative.")
    if llm.retry_base_delay <= 0 or llm.retry_max_delay < llm.retry_base_delay:
        raise ConfigError("Retry delays must be positive and max >= base.")
    if llm.min_call_interval < 0:
        raise ConfigError("min_call_interval cannot be negative.")

    if limits.max_steps < 1:
        raise ConfigError("max_steps must be at least 1.")
    if limits.max_seconds <= 0 or limits.exec_timeout <= 0 or limits.verify_timeout <= 0:
        raise ConfigError("Time budgets must be positive.")
    if limits.output_limit < 200:
        raise ConfigError("output_limit must be at least 200 characters.")
    if limits.token_budget < 1_000:
        raise ConfigError("token_budget must be at least 1000.")
    if limits.repeat_failure_limit < 2:
        raise ConfigError("repeat_failure_limit must be at least 2.")
    if limits.max_history_chars < 4_000:
        raise ConfigError("max_history_chars must be at least 4000.")

    # Safety: never point the sandbox or logs outside this project folder.
    for label, path in (
        ("workspace_root", config.sandbox.workspace_root),
        ("runs_root", config.sandbox.runs_root),
    ):
        if not _inside(path, PROJECT_ROOT):
            raise ConfigError(
                f"{label} must stay inside the project folder {PROJECT_ROOT}; got {path}"
            )
    if not config.sandbox.image:
        raise ConfigError("Sandbox image name cannot be empty.")
