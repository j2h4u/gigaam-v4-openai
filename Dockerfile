FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv-bin

FROM python:3.14-slim@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0 AS dependencies
COPY --from=uv-bin /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /build
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-install-project --python /usr/local/bin/python

FROM python:3.14-slim@sha256:6d1ef73b35eb9aa9e2e268517bc82e2e8ec7a74dbac397b46c70b020331084d0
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
