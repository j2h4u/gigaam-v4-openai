FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv-bin

FROM python:3.14-slim@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604 AS dependencies
COPY --from=uv-bin /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-install-project --python /usr/local/bin/python

FROM python:3.14-slim@sha256:f57c4c23b985d95deea5bc5249e2f9c8a512b4cc9d5d3fd31900cbd2f5f0a604
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates curl && rm -rf /var/lib/apt/lists/*
RUN groupadd --gid 10001 gigaam && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin gigaam \
    && mkdir /models /state /spool && chown 10001:10001 /models /state /spool
ENV HF_HOME=/models PYTHONUNBUFFERED=1
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /app
COPY --from=dependencies /opt/venv /opt/venv
COPY gigaam_service ./gigaam_service
USER 10001:10001
HEALTHCHECK --interval=20s --timeout=5s --start-period=10m CMD ["curl", "--fail", "--silent", "--show-error", "--max-time", "3", "http://127.0.0.1:8000/health"]
CMD ["uvicorn", "--factory", "gigaam_service.app:create_app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]
