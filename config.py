"""EDIT ME: the only file you normally touch to change provider or limits.

A "profile" is one OpenAI-compatible endpoint. It stores the base URL, a default
model, and the NAME of the environment variable holding the API key -- never
the key itself.

Priority of settings (highest wins):
    command-line flags  >  AGENT_* environment variables  >  this file  >  code defaults
"""

# Which profile to use. Must be a key of PROFILES below.
ACTIVE_PROFILE = "ollama"

# Add or edit profiles freely. "api_key_optional" is for local servers (Ollama)
# that ignore the key but still require the client to send one.
#
# "models" is an ORDERED fallback list. The agent uses the first one and switches
# to the next automatically if the provider answers 404 (model retired) or keeps
# answering 5xx (model overloaded). Each step logs which model was actually used.
PROFILES = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        # Verified working on this account. Google retires model names often;
        # `python -m agent.llm` is the two-second way to check a name.
        "models": ["gemini-3.5-flash", "gemini-flash-lite-latest"],
        "api_key_env": "GEMINI_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "models": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
        "api_key_env": "GROQ_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "models": [
            "meta-llama/llama-3.3-70b-instruct",
            "google/gemini-2.0-flash-001",
        ],
        "api_key_env": "OPENROUTER_API_KEY",
    },
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "models": ["meta/llama-3.3-70b-instruct"],
        "api_key_env": "NVIDIA_API_KEY",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "models": ["qwen2.5-coder:7b"],
        "api_key_env": "OLLAMA_API_KEY",
        "api_key_optional": True,
        "text_mode": True,
        "limits": {"max_seconds": 1800.0, "max_history_chars": 24000},
        "request_timeout": 300.0,
        "max_retries": 0,
        "min_call_interval": 0.0,
    },
}

# Optional model override (None = use the profile's fallback list).
# A string or a comma-separated string also works, e.g. "gemini-3.5-flash,gemini-flash-lite-latest".
MODEL = None

# LLM client behaviour.
LLM = {
    "temperature": 0.2,
    "max_tokens": None,       # None = let the provider decide
    "request_timeout": 120.0,  # seconds per HTTP request
    "max_retries": 4,          # extra attempts after a 429/5xx/network error
    "retry_base_delay": 2.0,   # backoff: 2s, 4s, 8s, 16s ... (capped below)
    "retry_max_delay": 30.0,
    "min_call_interval": 1.0,  # seconds between calls (free-tier friendliness)
}

# How hard the agent may work on one task.
LIMITS = {
    "max_steps": 20,
    "max_seconds": 600.0,       # wall-clock budget for the whole run
    "token_budget": 200_000,    # stop when total tokens exceed this
    "exec_timeout": 30.0,       # seconds per sandbox command
    "output_limit": 4000,       # chars of command output given back to the model
    "max_history_chars": 60_000,  # older observations get dropped beyond this
    "repeat_failure_limit": 3,  # identical failing action N times -> stuck
    "verify_timeout": 120.0,    # seconds for the final verification command
}

# Docker sandbox settings (used from phase 2 onwards).
SANDBOX = {
    "image": "agent-sandbox",
    "memory": "512m",
    "cpus": "1",
    "pids_limit": 100,
    "allow_network": False,     # network OFF by default; --allow-network is risky
}

# Fallback mode for models with unreliable function calling:
# the model writes one ```bash block per turn instead.
TEXT_MODE = False
