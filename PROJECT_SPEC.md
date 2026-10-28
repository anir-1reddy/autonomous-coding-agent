# PROJECT SPEC: Autonomous Coding Agent with Docker Sandbox

## 0. About me and how to work with me
- I'm a CS student (college project, team of students). I'm a BEGINNER with Docker
  and AI agents. Explain what you do in simple language, and explain every new
  concept the first time it appears (1-3 sentences, no lecturing).
- Work in PHASES (section 7). After each phase: run it, show proof it works,
  summarize what changed and why, commit to git, and WAIT for me to say
  "continue". Never jump ahead.
- If something fails: show the error, explain the cause in 1-2 sentences, then fix.
- Keep code simple, readable and commented. Small functions, type hints,
  docstrings. No heavy agent frameworks (no LangChain, CrewAI, AutoGen etc.).
  Allowed dependencies: openai (client library), pytest, python-dotenv,
  rich (optional pretty output), and the standard library. Ask before adding
  anything else.

## 1. Goal
Build, from scratch, an AUTONOMOUS CODING AGENT: a program that takes a task in
plain English (e.g. "write a CSV parser and make the tests pass"), then loops on
its own: think -> call a tool -> observe real output -> repeat, until the task is
done and VERIFIED or a budget runs out. ALL code the agent executes must run
inside an isolated DOCKER SANDBOX, never on my host machine.

What makes it different from a normal chatbot: it gets feedback from real
execution (errors, test results) and keeps iterating without a human.

The project must be demonstrable and measurable: a benchmark with a success rate.

## 2. Environment and hard constraints
- OS: Windows 11, PowerShell. Python 3.12+ on host. Docker Desktop installed.
- Work ONLY inside this project folder. Do not read, write or run anything
  outside it. Ask before installing global software or changing Docker settings.
- LLM access: the `openai` Python library against an OpenAI-compatible endpoint.
  Default provider: Google Gemini free tier
  (base_url https://generativelanguage.googleapis.com/v1beta/openai/).
  Everything must be configurable (base URL, model name, API-key ENV VAR NAME)
  so I can switch to Groq, OpenRouter, NVIDIA NIM or Ollama by editing config only.
- SECRETS: the API key is read ONLY from an environment variable (default
  GEMINI_API_KEY), optionally via a git-ignored .env file. NEVER hardcode, print,
  log or commit a key. Redact anything key-like from logs. Provide .env.example
  and a .gitignore (include .env, workspace/, runs/, __pycache__/, .venv/).
- The free tier has rate limits: add retry with exponential backoff on HTTP 429/5xx,
  and a small delay between calls (configurable).

## 3. Architecture (build this)

```
ai/
  PROJECT_SPEC.md
  README.md
  Dockerfile                 # sandbox image
  requirements.txt
  .env.example  .gitignore
  config.yaml (or config.py) # provider, model, limits, sandbox settings
  agent/
    __init__.py
    cli.py                   # entry point: python -m agent run "task" [options]
    config.py                # load/validate config + env
    llm.py                   # provider-agnostic LLM client (retry, backoff, usage)
    sandbox.py               # Docker container lifecycle + exec
    tools.py                 # tool definitions + implementations (run inside sandbox)
    loop.py                  # the agent loop, budgets, loop detection, verification
    prompts.py               # system prompt(s)
    logger.py                # JSON trajectory logging + secret redaction
  tasks/                     # benchmark tasks (section 6)
  bench/
    run_benchmark.py         # runs all tasks, writes results
    report.py                # turns results into results.md / results.csv
  tests/                     # pytest tests for the PROJECT itself
  workspace/                 # per-run scratch dirs (git-ignored)
  runs/                      # trajectory logs (git-ignored)
```

### 3.1 Sandbox (sandbox.py + Dockerfile)
- Image `agent-sandbox`: python:3.12-slim + git + pytest + a non-root user
  `agent` (home /home/agent) with WORKDIR /workspace. Handle Windows
  bind-mount permission issues so the non-root user can write to the workspace.
- One FRESH container per task run (unique name e.g. agent-sandbox-<run_id>),
  always destroyed in a `finally` block, even on crash or Ctrl+C. Also provide a
  `python -m agent cleanup` command that removes leftover containers.
- Hardening flags: --memory=512m --cpus=1 --pids-limit=100 --network none
  (network OFF by default; optional --allow-network flag documented as risky),
  --cap-drop ALL, --security-opt no-new-privileges, run as non-root.
- Only ./workspace/<run_id> is mounted at /workspace. Nothing else from the host.
- Every command has a timeout (default 30s, configurable) enforced inside the
  container (`timeout`) AND on the host side. Output is truncated to a limit
  (default ~4000 chars, keeping the head and tail with a "[truncated N chars]"
  marker).
- API: start(), exec(cmd, timeout) -> (exit_code, output), stop().

### 3.2 Tools (tools.py)
ALL tools execute INSIDE the container (never on the host). Prefer native
function/tool calling via the OpenAI-compatible API. Also implement a fallback
"text mode" (model emits one ```bash block per turn) switchable by config,
because some free models have flaky tool calling.
Tools:
- run_bash(command, timeout?)         -> exit code + combined output
- read_file(path, start_line?, end_line?)
- write_file(path, content)
- str_replace(path, old, new)         -> fails clearly if old is missing/ambiguous
- list_dir(path)
- run_tests(command?)                 -> runs pytest (or given command), returns summary
- finish(summary)                     -> agent claims it is done (triggers verification)
Validate paths (must stay within /workspace). Return clear, short error messages
the model can learn from.

### 3.3 Agent loop (loop.py)
```
messages = [system, task]
for step in 1..max_steps:
    reply = llm(messages, tools)
    execute tool call(s) in the sandbox
    append the observation to messages
    if finish() called -> run VERIFICATION; if it fails, feed the failure back
       and continue; if it passes -> status=success
stop conditions: success | max_steps | max_tokens/time budget | repeated-failure loop
```
- Budgets (configurable): max_steps (default 20), wall-clock limit, token budget.
- Loop detection: same command (or same tool+args) failing 3 times in a row ->
  inject a hint ("you're repeating yourself, try a different approach"); if it
  continues, stop with status=stuck.
- Context control: truncate long outputs; if history gets large, summarize or drop
  the oldest observations while keeping the task and the latest steps.
- VERIFICATION: a task is "success" ONLY if an independent check command (e.g.
  pytest, or a task-specific test) passes inside the sandbox. The model saying
  "done" is NOT enough.
- System prompt: tells the agent its role, that it's in a Linux sandbox with no
  internet, to work in small steps, to run/test its code, to read errors
  carefully, and to call finish only after tests pass.

### 3.4 Logging (logger.py)
Every run writes runs/<run_id>.json with: task, config (no secrets), model,
every step (model reply, tool name+args, output, duration, token usage), final
status (success | failed | max_steps | stuck | error), total steps/time/tokens.
Plus a pretty live console view of each step (use rich if allowed).

### 3.5 CLI (cli.py)
```
python -m agent run "task text" [--model M] [--max-steps N] [--check "pytest -q"]
                    [--repo PATH] [--allow-network] [--text-mode]
python -m agent cleanup
python -m agent replay runs/<run_id>.json    # pretty-print a past run
```
`--repo PATH` copies a local project into the run's workspace so the agent can
fix/extend existing code (never mount the original).

## 4. Security and safety requirements (must be documented in README)
- Explain what the sandbox protects against and what it does NOT (shared kernel,
  Docker isn't a perfect security boundary, don't mount secrets, don't
  enable network casually).
- Never run agent-generated code on the host. Never pass the API key into the
  container.
- Include a test that proves isolation: inside the sandbox, a request to the
  internet fails, a write outside /workspace is not visible on the host, and a
  runaway process (infinite loop / fork bomb attempt) is stopped by the
  timeout/limits.

## 5. Testing the project itself (tests/)
pytest tests for: output truncation, path validation, str_replace edge cases,
loop-detection logic, secret redaction, config loading, and the agent loop using
a MOCKED LLM (scripted replies) so the tests don't need an API key or network.
A separate marked integration test (`-m docker`) that needs Docker.

## 6. Benchmark (tasks/ + bench/)
- 15 small tasks in ./tasks/<task_id>/ each containing: task.md (the prompt given
  to the agent), starter files (maybe empty or buggy code), and a HIDDEN test
  file (tests_hidden/) that is NOT copied into the workspace until verification
  time, so the agent can't read it.
- Mix: 5 easy (write a function/script), 5 medium (implement a small module with
  edge cases, e.g. CSV parser, LRU cache, rate limiter), 5 bug-fix (given buggy
  code + a failing description).
- bench/run_benchmark.py: runs every task in a fresh sandbox with the same
  config, records success/failure, steps, time, tokens. Supports `--models a,b`
  to compare models and `--repeat N` for repeated runs (LLMs are nondeterministic).
- bench/report.py: produces results.md and results.csv with a per-task table,
  overall success rate, average steps/time/tokens, and a failure-reason summary.

## 7. PHASES (do one at a time, wait for "continue")
- Phase 0: Read agent.py and the Dockerfile that already exist in this folder
  (a working v1: LLM loop + docker exec). Summarize how they work in plain
  English and propose the migration plan to the structure in section 3.
  Change nothing. Also run `git init` if there's no repo.
- Phase 1: Project skeleton, config, .gitignore, .env.example, requirements.txt,
  and llm.py (provider-agnostic, retries, usage tracking). Prove it with a
  one-message test call.
- Phase 2: sandbox.py + hardened Dockerfile (non-root, limits, no network,
  cleanup). Prove isolation with the checks from section 4.
- Phase 3: tools.py (all tools) running inside the sandbox, with unit tests.
- Phase 4: loop.py (budgets, loop detection, context control, verification)
  + prompts.py + cli.py. Demo on 2 sample tasks end to end.
- Phase 5: logger.py (trajectories, redaction) + `replay` command.
- Phase 6: tests/ (mocked-LLM loop tests + Docker integration tests); all green.
- Phase 7: Benchmark tasks + run_benchmark.py + report.py. Run it, show results.
- Phase 8: README.md (architecture diagram in text, Windows setup, usage,
  security notes and limitations, benchmark results, ideas for future work) and
  a short DEMO.md script I can follow to present the project live.
- Stretch (only if I ask): a tiny web page to browse trajectories, a model
  comparison chart, GitHub-issue-to-patch mode.

## 8. Definition of done
- `python -m agent run "<task>"` solves simple tasks autonomously, using only the
  sandbox, and logs a full trajectory.
- Isolation tests pass; unit tests pass; no secret appears anywhere in the repo
  or logs.
- Benchmark runs end to end and produces a results table with a success rate.
- README + DEMO.md are complete and accurate.
- I can explain every file in my own words (so keep the code simple and
  commented; at the end give me a "file-by-file explainer" and 10 likely viva
  questions with short answers).

## 9. Rules for risky actions
Ask me BEFORE: deleting files outside tmp/workspace dirs, `docker system prune`,
installing global packages, changing Docker/WSL settings, running anything with
--allow-network, or anything that touches outside this folder.
