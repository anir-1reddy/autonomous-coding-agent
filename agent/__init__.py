"""Autonomous coding agent with a Docker sandbox.

Package layout (built phase by phase):
    config.py   load + validate settings, read API key from the environment
    llm.py      provider-agnostic chat client (retry, backoff, token usage)
    sandbox.py  Docker container lifecycle and command execution   (phase 2)
    tools.py    the tools the model may call, all inside the sandbox (phase 3)
    loop.py     the agent loop: budgets, loop detection, verification (phase 4)
    prompts.py  system prompts                                     (phase 4)
    logger.py   JSON trajectory logging + secret redaction          (phase 5)
    cli.py      `python -m agent ...` entry point                   (phase 4)
"""

__version__ = "0.1.0"
