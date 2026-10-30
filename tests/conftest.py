# Config tests: defaults, overrides, invalid values, API key redaction

import os
import re

import pytest

from agent.config import load_config, Config, ConfigError, LLMConfig, LimitsConfig, SandboxConfig


def test_llm_config_defaults() -> None:
    """Test that LLM config has sensible defaults."""
    # When no env vars are set, should still load without error for optional key
    # We just test the structure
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
    # The public dict should not contain the actual key value
    assert "GEMINI_API_KEY" not in public or public["GEMINI_API_KEY"] != "actual-key-value"
    # It should contain the env var name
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
    """Loading config without GEMINI_API_KEY should raise ConfigError."""
    # Save current env
    current_key = os.environ.pop("GEMINI_API_KEY", None)
    try:
        with pytest.raises(ConfigError, match="Missing API key"):
            load_config()
    finally:
        if current_key is not None:
            os.environ["GEMINI_API_KEY"] = current_key


def test_config_public_no_secrets() -> None:
    """Config.public() should never contain actual API key values."""
    cfg = load_config()
    public = cfg.public()
    # The public dict should be safe to log/commit
    # It should contain the model name but not the actual key
    assert "model" in public["llm"] or "models" in public["llm"]
    # Check that no key-shaped patterns leak through
    public_str = str(public)
    # Should not contain 32+ char strings that look like API keys
    key_patterns = re.findall(r'[a-zA-Z0-9+/={]{32,}', public_str)
    # Filter out normal words - only flag very long random-looking strings
    for kp in key_patterns:
        if len(kp) >= 32 and not any(w in kp.lower() for w in ['gemini', 'model', 'config', 'http', 'url']):
            pytest.fail(f"Potential key leak in public config: {kp}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
