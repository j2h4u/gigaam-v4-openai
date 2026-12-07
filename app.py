import json
import logging
import os
import resource
import secrets
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, Request
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException

from audio_io import AudioDecodeError, UploadStorageError, UploadTooLarge, decode_pcm, upload_form
from transcription import AudioDurationError, AudioStorageError, transcribe_audio
from gigaam_adapter import transcribe as recognize
from fastapi.responses import JSONResponse, PlainTextResponse
from transformers import AutoModel

MODEL = "gigaam-v4"
TRANSCRIPTIONS = "/v1/audio/transcriptions"
REVISION = "9fe3ebf50c9e0cce5eed60d546938632238b6a96"
MAX_BYTES = 12 * 1024**3
API_KEY = os.environ["API_KEY"]
if not API_KEY:
    raise ValueError("API_KEY is required")

torch.set_num_threads(4)
engine = AutoModel.from_pretrained(
    "ai-sage/GigaAM-v4",
    revision=REVISION,
    trust_remote_code=True,
    device="cpu",
    fp16_encoder=False,
).eval()
inference_lock = Lock()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
request_log = logging.getLogger("gigaam.requests")
request_log.setLevel(logging.INFO)
request_log.propagate = False
request_log.addHandler(logging.StreamHandler())
request_log.addHandler(RotatingFileHandler(
    "/state/requests.jsonl", maxBytes=20 * 1024 * 1024, backupCount=4, encoding="utf-8",
))


def linux_counters():
    counters = {}
    for scope, root in (("container", Path("/sys/fs/cgroup")), ("host", Path("/proc/pressure"))):
        for kind in ("cpu", "io", "memory"):
            path = root / (f"{kind}.pressure" if scope == "container" else kind)
            try:
                for line in path.read_text().splitlines():
                    label, *fields = line.split()
                    total = next(field for field in fields if field.startswith("total="))
                    counters[f"{scope}_{kind}_{label}_us"] = int(total.split("=")[1])
            except (OSError, ValueError, StopIteration):
                continue
    for name, fields in (
        ("cpu.stat", {"nr_throttled", "throttled_usec"}),
        ("memory.events", {"high", "max", "oom"}),
    ):
        try:
            for line in (Path("/sys/fs/cgroup") / name).read_text().splitlines():
                field, value = line.split()
                if field in fields:
                    counters[f"container_{name}_{field}"] = int(value)
        except (OSError, ValueError):
            continue
    return counters


def runqueue_ns():
    try:
        return int(Path("/proc/thread-self/schedstat").read_text().split()[1])
    except (OSError, ValueError, IndexError):
        return None


@contextmanager
def measure_stage(metrics, name):
    start = time.perf_counter()
    cpu = time.process_time()
    thread_cpu = time.thread_time()
    runqueue = runqueue_ns()
    usage = resource.getrusage(resource.RUSAGE_THREAD)
    try:
        yield
    finally:
        wall = time.perf_counter() - start
        process_seconds = time.process_time() - cpu
        thread_seconds = time.thread_time() - thread_cpu
        current_queue = runqueue_ns()
        current_usage = resource.getrusage(resource.RUSAGE_THREAD)
        values = {
            "wall_ms": round(wall * 1000, 3),
            "process_cpu_ms": round(process_seconds * 1000, 3),
            "thread_cpu_ms": round(thread_seconds * 1000, 3),
            "major_faults": current_usage.ru_majflt - usage.ru_majflt,
            "voluntary_switches": current_usage.ru_nvcsw - usage.ru_nvcsw,
            "involuntary_switches": current_usage.ru_nivcsw - usage.ru_nivcsw,
        }
        if current_queue is not None and runqueue is not None:
            values["thread_runqueue_ms"] = round((current_queue - runqueue) / 1e6, 3)
        stage = metrics.setdefault("stages", {}).setdefault(name, {})
        for key, value in values.items():
            stage[key] = round(stage.get(key, 0) + value, 3) if isinstance(value, float) else stage.get(key, 0) + value
        stage["count"] = stage.get("count", 0) + 1


def error(status, message):
    return JSONResponse(
        {"error": {"message": message, "type": "invalid_request_error"}},
        status_code=status,
    )


@app.middleware("http")
async def log_request(request: Request, call_next):
    started = time.perf_counter()
    request_id = secrets.token_hex(8)
    path = request.url.path
    metrics = {}
    request.state.metrics = metrics
    request.state.started = started
    counters_before = linux_counters() if path == TRANSCRIPTIONS else {}
    status = 500
    try:
        if path.startswith("/v1/") and not secrets.compare_digest(
            request.headers.get("authorization", "").encode(), f"Bearer {API_KEY}".encode()
        ):
            response = error(401, "Invalid API key")
        elif request.method == "POST" and path == TRANSCRIPTIONS:
            size = request.headers.get("content-length")
            if size is not None and (not size.isdecimal() or int(size) > MAX_BYTES):
                response = error(413 if size.isdecimal() else 400, "Upload exceeds 12 GiB" if size.isdecimal() else "Invalid Content-Length")
            else:
                response = await call_next(request)
        else:
            response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        status = response.status_code
        return response
    finally:
        elapsed = time.perf_counter() - started
        if counters_before:
            metrics["linux_deltas"] = {
                key: value - counters_before[key]
                for key, value in linux_counters().items()
                if key in counters_before and value >= counters_before[key]
            }
        request_log.info(json.dumps({
            "event": "http_request",
            "timestamp": datetime.now(UTC).isoformat(),
            "request_id": request_id,
            "method": request.method,
            "route": path if path in {"/health", "/v1/models", TRANSCRIPTIONS} else None,
            "status": status,
            "model": MODEL,
            "revision": REVISION,
            "runtime": "pytorch",
            "runtime_version": torch.__version__,
            "request_seconds": round(elapsed, 6),
            **metrics,
        }))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [
        {"id": MODEL, "object": "model", "created": 0, "owned_by": "local"}
    ]}


@app.post(TRANSCRIPTIONS)
async def transcribe(request: Request):
    metrics = request.state.metrics
    metrics.update(metrics_version=3, ffmpeg_runs=0)
    try:
        async with upload_form(request) as form:
            file = form.get("file")
            model = form.get("model")
            response_format = form.get("response_format", "json")
            granularities = form.getlist("timestamp_granularities[]") + form.getlist("timestamp_granularities")
            metrics.update(
                upload_bytes=file.size if isinstance(file, UploadFile) else None,
                requested_model=model if model in {MODEL, "whisper-1"} else None,
                response_format=response_format if response_format in {"json", "text", "verbose_json"} else None,
                timestamp_granularities=granularities if all(x in {"segment", "word"} for x in granularities) else None,
                stream=form.get("stream") if form.get("stream") in ("true", "false", "True", "False", "0", "1") else None,
            )
            if not isinstance(file, UploadFile):
                return error(400, "An audio file is required")
            if model not in {MODEL, "whisper-1"}:
                return error(400, f"Use model {MODEL}")
            if response_format not in {"json", "text", "verbose_json"}:
                return error(400, "Supported response formats: json, text, verbose_json")
            if any(value not in {"segment", "word"} for value in granularities):
                return error(400, "Supported timestamp granularities: segment, word")
            if granularities and response_format != "verbose_json":
                return error(400, "Timestamp granularities require verbose_json")
            if form.get("language") not in (None, "", "ru", "en"):
                return error(400, "Supported languages: ru, en")
            if form.get("prompt") not in (None, ""):
                return error(400, "Prompt is not supported")
            if form.get("temperature") not in (None, "", "0", "0.0"):
                return error(400, "Temperature is not supported")
            if form.get("stream") not in (None, "", "false", "False", "0"):
                return error(400, "Streaming is not supported")
            if form.get("chunking_strategy") not in (None, "", "auto"):
                return error(400, "Supported chunking strategy: auto")
            supported = {"chunking_strategy", "file", "model", "response_format", "timestamp_granularities[]", "timestamp_granularities", "language", "prompt", "temperature", "stream"}
            if any(key not in supported for key in form):
                return error(400, "Unsupported transcription parameter")
            language = form.get("language") or "unknown"
            metrics["before_handler_seconds"] = round(time.perf_counter() - request.state.started, 6)
            result = await run_in_threadpool(
                transcribe_audio, file, engine, inference_lock, metrics, measure_stage,
                "word" in granularities, decode_pcm, recognize,
            )
    except (MultiPartException, KeyError):
        return error(400, "Invalid multipart form")
    except UploadTooLarge:
        return error(413, "Upload exceeds 12 GiB")
    except (UploadStorageError, AudioStorageError):
        return error(507, "Insufficient upload storage")
    except AudioDecodeError:
        return error(400, "Unable to decode audio")
    except AudioDurationError:
        return error(400, "Audio must contain up to 10 hours")

    text = result["text"]
    if response_format == "text":
        return PlainTextResponse(text)
    if response_format == "json":
        return {"text": text}
    response = {"task": "transcribe", "language": {"ru": "russian", "en": "english"}.get(language, "unknown"), "duration": result["duration"], "text": text}
    if not granularities or "segment" in granularities:
        response["segments"] = [{"id": i, "start": segment["start"], "end": segment["end"], "text": segment["text"]} for i, segment in enumerate(result["segments"])]
    if "word" in granularities:
        response["words"] = [word for segment in result["segments"] for word in segment.get("words", [])]
    return response
