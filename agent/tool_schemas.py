"""OpenAI-compatible function/tool schemas for the seven sandbox tools."""

from __future__ import annotations

from typing import Any

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_bash",
            "description": (
                "Run a bash command inside /workspace in the isolated Linux sandbox. "
                "Returns the exit code and combined stdout/stderr (truncated if long)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute inside /workspace.",
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Optional timeout in seconds (default 30).",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a UTF-8 text file inside /workspace. Optionally specify 1-based "
                "inclusive start_line and end_line."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to /workspace (or /workspace/...).",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Optional 1-based starting line number (inclusive).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional 1-based ending line number (inclusive).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create or overwrite a UTF-8 text file inside /workspace (max 1 MB). "
                "Parent directories inside /workspace are created automatically."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to /workspace (or /workspace/...).",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write (at most 1 MB).",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "str_replace",
            "description": (
                "Replace an exact, unique block of text `old` with `new` inside a file "
                "in /workspace. Fails if `old` is missing or appears more than once."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path relative to /workspace (or /workspace/...).",
                    },
                    "old": {
                        "type": "string",
                        "description": "Exact existing text to find (must match once).",
                    },
                    "new": {
                        "type": "string",
                        "description": "Replacement text.",
                    },
                },
                "required": ["path", "old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories inside a /workspace path.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Directory path under /workspace (default '.').",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": (
                "Run the test suite inside /workspace (defaults to `pytest -q`) and "
                "return PASSED/FAILED with the test output."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Optional custom test command (default 'pytest -q').",
                    },
                    "timeout": {
                        "type": "number",
                        "description": "Optional timeout in seconds (default 60).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": (
                "Call ONLY when the task is complete and tests pass. Triggers final "
                "verification in the agent loop."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Brief summary of what was built or fixed.",
                    },
                },
                "required": ["summary"],
            },
        },
    },
]

TOOLS = TOOL_DEFINITIONS
OPENAI_TOOLS = TOOL_DEFINITIONS
TOOL_SCHEMAS = TOOL_DEFINITIONS
TOOL_NAMES: tuple[str, ...] = tuple(t["function"]["name"] for t in TOOL_DEFINITIONS)


def tool_definitions() -> list[dict[str, Any]]:
    """Return a copy of the OpenAI tool definitions list."""
    return list(TOOL_DEFINITIONS)
