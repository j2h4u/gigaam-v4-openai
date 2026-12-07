FROM python:3.14-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg ca-certificates curl && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchaudio==2.11.0
RUN pip install --no-cache-dir transformers==4.57.6 fastapi==0.135.3 uvicorn==0.42.0 python-multipart==0.0.22 omegaconf sentencepiece soundfile
RUN groupadd --gid 10001 gigaam && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin gigaam \
    && mkdir /models /state /spool && chown 10001:10001 /models /state /spool
ENV HF_HOME=/models PYTHONUNBUFFERED=1
WORKDIR /app
COPY app.py transcription.py audio_io.py gigaam_adapter.py ./
USER 10001:10001
HEALTHCHECK --interval=20s --timeout=5s --start-period=10m CMD ["curl", "--fail", "--silent", "--show-error", "--max-time", "3", "http://127.0.0.1:8000/health"]
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
