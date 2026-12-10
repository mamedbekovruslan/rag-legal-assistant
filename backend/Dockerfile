# syntax=docker/dockerfile:1

# Both stages must use the same Python image (the virtualenv is copied between them).
# Written inline, not via ARG, so Dependabot can see and update it.

# CI reads the uv version from this line (.github/workflows/ci.yml); keep the format.
FROM ghcr.io/astral-sh/uv:0.13.13 AS uv

# --- Stage 1: install dependencies into a virtualenv ---
FROM python:3.12.16-slim-trixie AS builder
COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app
# Only the lock files first: this layer is rebuilt when dependencies change, not on every code edit.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --extra embeddings --no-install-project

# --- Stage 2: runtime image without uv and build caches ---
FROM python:3.12.16-slim-trixie AS runtime

RUN groupadd --system app && useradd --system --gid app --no-create-home --shell /usr/sbin/nologin app
RUN install -d -o app -g app /app/model-cache

WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY alembic.ini ./
COPY migrations ./migrations
COPY app ./app

ENV PATH="/app/.venv/bin:${PATH}" \
    HF_HOME=/app/model-cache \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Files stay owned by root and read-only for the app user.
USER app

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]

# Apply migrations, then replace the shell with uvicorn so it receives stop signals directly.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --no-server-header"]
