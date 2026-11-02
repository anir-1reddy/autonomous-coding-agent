# Autonomous Coding Agent

A local-first coding agent that edits code in disposable Docker sandboxes. It supports Ollama, a token-protected local web UI, run replay, and a benchmark suite.

## Requirements

- Python 3.11 or later
- Docker Desktop running
- Ollama running locally with `qwen2.5-coder:7b` available

Install Python dependencies and build the sandbox image:

```powershell
python -m pip install -r requirements.txt
ollama pull qwen2.5-coder:7b
docker build -t agent-sandbox .
```

The project config selects the local Ollama profile by default (`http://localhost:11434/v1`). No cloud API key is needed. `.env` is ignored by Git; keep real credentials there if you switch to a cloud provider.

## Run the web UI

```powershell
python -m web
```

Open the full tokenized URL printed at startup. The UI can start and stop runs, display live output and verification, replay saved runs, and launch benchmarks.

## Run from the command line

```powershell
python -m agent run "Write fizzbuzz.py and tests for numbers 1 to 30"
```

Runs are isolated under `workspace/` and logs are stored under `runs/`. Those generated files are excluded from Git.

## Benchmarks

Start a small benchmark from the web UI, or run:

```powershell
python bench/run_benchmark.py --limit 3
python bench/report.py
```

Benchmark tasks and hidden checks are under `tasks/`. Result files are written to `results/`, which is excluded from Git.
