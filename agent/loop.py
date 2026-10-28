"""
The main agent loop.

Flow each step:
1. Call the LLM with the current messages and available tools
2. Execute any tool calls inside the sandbox
3. Append the model reply and observations to messages
4. Check loop detection, budgets, and verification gate
5. Repeat until a terminal status is reached

Terminal statuses: success | failed | max_steps | stuck | budget | error
"""

import json
import time
import signal
import sys
from typing import Any, Optional

from agent.config import load_config
from agent.sandbox import Sandbox, FinishedSignal, PathError
from agent.tools import (
    execute_tool,
    TOOL_FUNCTIONS,
    TOOL_NAMES,
    finish,
    is_safe_path,
    resolve_path,
    apply_str_replace,
    check_file_size,
    truncate_output,
)
from agent.prompts import __doc__ as SYSTEM_PROMPT


def run_agent(
    sandbox: Sandbox,
    task: str,
    *,
    max_steps: int = 20,
    check_cmd: Optional[str] = None,
    text_mode: bool = False,
    repo_path: Optional[str] = None,
) -> str:
    """
    Run the agent loop until the task is complete or a budget is exhausted.

    Returns the final status string.
    """
    # Handle sandbox restart note globally
    restart_note = ""

    # Setup signal handler for clean container destruction
    def cleanup(signum=None, frame=None):
        try:
            sandbox.stop()
        except Exception:
            pass
        sys.exit(0)
    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    # If a repo path is given, copy it into the sandbox workspace
    if repo_path:
        print(f"Copying project from {repo_path} into workspace...")
        # Copy all files from the local repo into /workspace in the sandbox
        script = (
            "import os, shutil\n"
            f"src = {repo_path!r}\n"
            f"dst = {('/workspace' + os.path.sep + '__repo')!r}\n"
            "if os.path.exists(dst):\n"
            "    shutil.rmtree(dst)\n"
            "shutil.copytree(src, dst)\n"
            "print(f'Copied repo to {dst}')\n"
        )
        sandbox.exec(script, timeout=30.0)

    # Initialize context: system prompt + task
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Task: {task}"},
    ]

    # Loop detection: count consecutive failures for same tool+args
    failure_counts: dict[str, int] = {}

    # History trimming threshold
    max_history_chars = 60_000

    # Wall-clock and token tracking
    start_time = time.time()
    max_wall_seconds = 600.0  # 10 minutes default
    token_usage = 0

    for step in range(1, max_steps + 1):
        elapsed = time.time() - start_time
        if elapsed > max_wall_seconds:
            return "budget"

        # === 1. Call the LLM ===
        try:
            from openai import OpenAI

            cfg = load_config()
            client = OpenAI(
                api_key=os.environ.get(cfg.llm.api_key_env, ""),
                base_url=cfg.llm.base_url,
            )

            # Build tool schemas from our tool definitions
            tool_schemas = [
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": schema["function"]["parameters"],
                    },
                }
                for name, desc, schema in [
                    ("run_bash", "Run a bash command", TOOL_SCHEMAS[0]),
                    ("read_file", "Read a file", TOOL_SCHEMAS[1]),
                    ("write_file", "Write a file", TOOL_SCHEMAS[2]),
                    ("str_replace", "Replace text in a file", TOOL_SCHEMAS[3]),
                    ("list_dir", "List a directory", TOOL_SCHEMAS[4]),
                    ("run_tests", "Run tests", TOOL_SCHEMAS[5]),
                    ("finish", "Finish the task", TOOL_SCHEMAS[6]),
                ]
            ]

            reply = client.chat.completions.create(
                model=cfg.llm.model,
                messages=messages,
                tools=tool_schemas,
                tool_choice="auto",
                temperature=cfg.llm.temperature,
            )
        except Exception as e:
            return f"error: LLM call failed: {e}"

        # Parse the reply
        msg_content = reply.choices[0].message.content or ""
        tool_calls = getattr(reply.choices[0].message, "tool_calls", None) or []

        # === 2. Handle finish() call ===
        if any(t.name == "finish" for t in tool_calls):
            # Extract the summary
            for tc in tool_calls:
                if tc.name == "finish":
                    args = {}
                    try:
                        args = json.loads(tc.arguments)
                    except json.JSONDecodeError:
                        pass
                    summary = args.get("summary", "")
                    # Run verification
                    verification_cmd = check_cmd or "pytest -q"
                    print(f"\n=== Verification: running '{verification_cmd}' ===")
                    with Sandbox(sandbox.config) as ver_sb:
                        ver_out = ver_sb.exec(verification_cmd, timeout=120.0)
                    if ver_out.exit_code == 0:
                        print(f"=== Verification PASSED: {summary} ===")
                        return "success"
                    else:
                        print(f"=== Verification FAILED ===")
                        print(f"Failure output: {ver_out.output}")
                        # Feed the failure back to the model
                        messages.append({
                            "role": "tool",
                            "content": f"Verification failed:\n{ver_out.output}",
                            "tool_call_id": tc.id,
                        })
                        # Start next iteration with a hint to try differently
                        messages.append({
                            "role": "user",
                            "content": "The verification check failed. Try a different approach while keeping working files intact.",
                        })
                        continue

        # === 3. Execute tool calls ===
        observations = []
        for tc in tool_calls:
            name = tc.name
            args = json.loads(tc.arguments) if tc.arguments else {}

            if name not in TOOL_FUNCTIONS:
                obs = f"ERROR: unknown tool {name}"
                observations.append((name, obs))
                continue

            # Execute the tool
            try:
                result = TOOL_FUNCTIONS[name](sandbox, **args)
            except Exception as e:
                result = f"ERROR: {name} raised {e}"

            # Check for sandbox restart
            if "sandbox was restarted" in result:
                restart_note = "\n[sandbox was restarted, only /workspace files persist.]"

            # Format observation
            if text_mode:
                # In text mode, we just include the raw result
                obs = f"{result}{restart_note}"
            else:
                obs = f"exit_code={result.split(chr(10))[0] if '\n' in result else result}\n{result}\n"
                # Truncate long observations
                if len(obs) > 4000:
                    obs, _ = truncate_output(obs, 4000)
                    obs = obs + "[truncated]"
            observations.append((name, obs))

            # Loop detection: track failing tool+args
            key = f"{name}:{json.dumps(args, sort_keys=True)}"
            failure_counts[key] = failure_counts.get(key, 0) + 1
            if failure_counts[key] >= 3:
                # Inject hint to the model
                hint = f"\n--- Loop detection: you've tried '{name}' with those args 3 times in a row.\n    Please try a different approach."---
                messages.append({
                    "role": "user",
                    "content": hint,
                })
                # Reset the counter so we don't immediately stop again
                failure_counts[key] = 0

        # === 4. Append model reply and observations to messages ===
        # Build the observation block
        obs_blocks = []
        for name, obs in observations:
            obs_blocks.append(f"\nTool '{name}' output:\n{obs}")

        # Append the model's reply
        msg = {"role": "assistant", "content": msg_content}
        messages.append(msg)

        # Append observations
        for name, obs in observations:
            messages.append({
                "role": "tool",
                "content": obs_blocks.pop(0) if obs_blocks else obs,
            })

        # Check context size and trim if needed
        total_history = "\n".join(
            f"{m['role']}: {m['content']}" for m in messages[-20:]
        )
        if len(total_history.encode('utf-8')) > max_history_chars:
            # Keep system prompt, task, and latest steps; drop oldest observations
            # Rebuild messages keeping only essential parts
            sys_prompt_msg = messages[0]
            task_msg = messages[1]
            # Keep last few messages
            messages = [sys_prompt_msg, task_msg] + messages[-10:]

    # Exceeded max_steps
    return "max_steps"


def finish(summary: str = "") -> str:
    """Signal that the agent has finished building something."""
    return f"FINISHED: {summary}"
