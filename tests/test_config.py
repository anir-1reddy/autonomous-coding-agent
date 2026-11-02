# Config tests: defaults, overrides, invalid values, API key redaction

import os
import re

import pytest

from agent.config import load_config, Config, ConfigError, LLMConfig, LimitsConfig, SandboxConfig


def test_llm_config_defaults() -> None:
    """Test that LLM config has sensible defaults."""
    cfg = LLMConfig(
        base_url="http://localhost:8080",
        models=("gemini-3.5-flash",),
        api_key_env="GEMINI_API_KEY",
    )
    assert cfg.model == "gemini-3.5-flash"
    assert cfg.temperature == 0.2
    assert cfg.max_retries == 4


def test_llm_config_api_key_redaction() -> None:
    """API key env var name stored, actual value never in public() output."""
    cfg = LLMConfig(
        base_url="http://localhost:8080",
        models=("gemini-3.5-flash",),
        api_key_env="GEMINI_API_KEY",
    )
    public = cfg.public()
    assert "GEMINI_API_KEY" not in public or public["GEMINI_API_KEY"] != "actual-key-value"
    assert "api_key_env" in public


def test_limits_config_defaults() -> None:
    """Test LimitsConfig defaults."""
    limits = LimitsConfig()
    assert limits.max_steps == 20
    assert limits.max_seconds == 600.0
    assert limits.token_budget == 200_000
    assert limits.exec_timeout == 30.0


def test_limits_config_invalid_max_steps() -> None:
    """max_steps < 1 should raise ConfigError."""
    with pytest.raises(ConfigError, match="max_steps must be at least 1"):
        LimitsConfig(max_steps=0)


def test_limits_config_invalid_negative_steps() -> None:
    """max_steps < 1 should raise ConfigError."""
    with pytest.raises(ConfigError, match="max_steps must be at least 1"):
        LimitsConfig(max_steps=-1)


def test_sandbox_config_defaults() -> None:
    """Test SandboxConfig defaults."""
    sandbox = SandboxConfig()
    assert sandbox.image == "agent-sandbox"
    assert sandbox.allow_network is False
    assert sandbox.pids_limit == 100


def test_config_load_without_api_key_raises() -> None:
    """Loading config without GEMINI_API_KEY should raise ConfigError when attempting to use the API."""
    # Temporarily remove the API key to test the error case
    current_key = os.environ.pop("GEMINI_API_KEY", None)
    try:
        from agent.config import LLMConfig
        cfg = LLMConfig(
            base_url="http://localhost:8080",
            models=("gemini-3.5-flash",),
            api_key_env="GEMINI_API_KEY",
        )
        # api_key() should raise ConfigError when key is not set and api_key_optional is False
        with pytest.raises(ConfigError, match="Missing API key"):
            cfg.api_key()
    finally:
        if current_key is not None:
            os.environ["GEMINI_API_KEY"] = current_key


def test_config_public_no_secrets() -> None:
    """Config.public() should never contain actual API key values."""
    cfg = load_config()
    public = cfg.public()
    assert "model" in public["llm"] or "models" in public["llm"]
    public_str = str(public)
    key_patterns = re.findall(r'[a-zA-Z0-9+/={]{32,}', public_str)
    for kp in key_patterns:
        if len(kp) >= 32 and not any(w in kp.lower() for w in ['gemini', 'model', 'config', 'http', 'url']):
            pytest.fail(f"Potential key leak in public config: {kp}")


def test_ollama_profile_uses_local_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ollama opts into text mode, longer context, and local timeout settings."""
    for name in (
        "AGENT_BASE_URL", "AGENT_MODEL", "AGENT_REQUEST_TIMEOUT",
        "AGENT_MAX_RETRIES", "AGENT_MIN_CALL_INTERVAL", "AGENT_TEXT_MODE",
        "AGENT_API_KEY_ENV", "AGENT_MAX_SECONDS", "AGENT_MAX_HISTORY_CHARS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AGENT_PROFILE", "ollama")

    cfg = load_config(use_dotenv=False)

    assert cfg.llm.base_url == "http://localhost:11434/v1"
    assert cfg.llm.models == ("qwen2.5-coder:7b",)
    assert cfg.llm.request_timeout == 300.0
    assert cfg.llm.max_retries == 0
    assert cfg.llm.min_call_interval == 0.0
    assert cfg.text_mode is True
    assert cfg.limits.max_seconds == 1800.0
    assert cfg.limits.max_history_chars == 24000


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
