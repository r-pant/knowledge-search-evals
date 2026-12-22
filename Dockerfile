FROM astral/uv:python3.13-trixie-slim

RUN apt-get update && apt-get install --yes --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra tracing --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --extra tracing

RUN useradd --create-home app && mkdir data && chown app data
USER app
CMD ["uvicorn", "--factory", "knowledge_search.service:app_from_environment", "--host", "0.0.0.0", "--port", "8000"]
