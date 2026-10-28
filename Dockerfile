# Sandbox image: Python 3.12 + git + pytest, running as an unprivileged user.
# Build with:  docker build -t agent-sandbox .
FROM python:3.12-slim

# Cleaner Python inside containers: no .pyc files, unbuffered output.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# git is needed for repos/patches; pytest is what the agent uses to check itself.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN pip install pytest

# Non-root user (UID 1000). The agent's shell runs as this user, so it cannot
# modify the system, install packages, or escalate to root.
RUN useradd --create-home --uid 1000 --shell /bin/bash agent \
    && mkdir -p /workspace \
    && chown agent:agent /workspace

# git refuses to work in a directory owned by another user (our Windows bind
# mount appears as root-owned), so mark /workspace as safe for everyone.
RUN git config --system --add safe.directory /workspace

USER agent
WORKDIR /workspace

# Keep the container alive; the agent's commands arrive via `docker exec`.
CMD ["sleep", "infinity"]
