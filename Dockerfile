   
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    BROUTEGPT_NO_SANDBOX=1 \
    OLLAMA_BASE_URL=http://host.docker.internal:11434

# Install git (required for shadow-Git checkpoints & worktrees), bubblewrap, and optional doc tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    bubblewrap \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Configure default git identity inside container for shadow-Git & milestone commits
RUN git config --system user.name "broutegpt" && \
    git config --system user.email "agent@broutegpt.local"

WORKDIR /app

# Copy package definition and source modules
COPY pyproject.toml README.md broutegpt.py ./
COPY broutegpt_core ./broutegpt_core
COPY broutegpt_agent ./broutegpt_agent

# Install broutegpt into the container environment
RUN pip install --no-cache-dir .

# Create default mount points for workspaces and chatbot artifacts
RUN mkdir -p /workspace /app/chatbot_outputs

ENTRYPOINT ["broutegpt"]
CMD ["--doctor"]
