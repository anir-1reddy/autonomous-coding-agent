import os, re, subprocess, sys, time
from pathlib import Path
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["GEMINI_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
MODEL = "gemini-flash-latest"   # same name that worked in test_llm.py
IMAGE = "agent-sandbox"         # the image you built in Exercise 4
CONTAINER = "sandbox"
MAX_STEPS = 15

SYSTEM = """You are an autonomous coding agent working inside a Linux sandbox.
Your working directory is /workspace. You have no internet access.
Each turn: write one short sentence of thinking, then EXACTLY ONE bash command
inside a ```bash code block. You will then see the command's output.
Create files with: cat <<'EOF' > file.py ... EOF
Run and test your work. When the task is fully done AND verified, reply with:
````bash
echo TASK_COMPLETE
```"""


def start_sandbox():
    subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
    workspace = Path("workspace").resolve()
    workspace.mkdir(exist_ok=True)
    subprocess.run([
        "docker", "run", "-d", "--name", CONTAINER,
        "--memory=512m", "--cpus=1", "--pids-limit=100", "--network", "none",
        "-v", f"{workspace}:/workspace", "-w", "/workspace",
        IMAGE, "sleep", "infinity",
    ], check=True)


def run_in_sandbox(cmd, timeout=30):
    try:
        result = subprocess.run(
            ["docker", "exec", CONTAINER, "timeout", str(timeout), "bash", "-c", cmd],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout + 10,
        )
        out = result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        out = "ERROR: command timed out"
    out = out.strip() or "(no output)"
    return out[:4000]   # don't flood the context window


def run_agent(task):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Task: {task}"},
    ]
    for step in range(1, MAX_STEPS + 1):
        reply = client.chat.completions.create(
            model=MODEL, messages=messages
        ).choices[0].message.content or ""
        print(f"\n===== step {step} =====\n{reply}")
        messages.append({"role": "assistant", "content": reply})

        match = re.search(r"```bash\n(.*?)```", reply, re.DOTALL)
        if not match:
            messages.append({"role": "user",
                             "content": "Reply with exactly one ```bash block."})
            continue

        cmd = match.group(1).strip()
        if "TASK_COMPLETE" in cmd:
            print("\n✅ Agent says the task is complete.")
            return
        output = run_in_sandbox(cmd)
        print(f"--- output ---\n{output}")
        messages.append({"role": "user", "content": f"Output:\n{output}"})
        time.sleep(2)   # be gentle with free-tier rate limits

    print("\n⛔ Hit the step limit without finishing.")


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or "Write fizzbuzz.py for 1 to 30, then write a pytest test for it and make the tests pass."
    start_sandbox()
    run_agent(task)