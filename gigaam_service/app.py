import asyncio
import json
import logging
import os
import re
import resource
import secrets
import time
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import cast

import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette._utils import get_route_path
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from gigaam_service.audio_io import AudioDecodeError, UploadStorageError, UploadTooLargeError, decode_pcm, upload_form
from gigaam_service.config import AUDIO, MODEL, RUNTIME, SCHEDULING
from gigaam_service.gigaam_adapter import BackgroundBusyError, InferenceGate, RequestLease, load_engine
from gigaam_service.gigaam_adapter import transcribe as recognize
from gigaam_service.transcription import AudioDurationError, AudioStorageError, Result, transcribe_audio

TRANSCRIPTIONS = "/v1/audio/transcriptions"
API_KEY = os.environ["API_KEY"]
if not API_KEY:
    raise ValueError("API_KEY is required")

torch.set_num_threads(RUNTIME.torch_threads)
logging.getLogger("uvicorn.error").info("PyTorch CPU threads: %d", RUNTIME.torch_threads)


engine = load_engine()

inference_gate = InferenceGate()
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


class LeaseMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        lease = RequestLease(inference_gate)
        scope.setdefault("state", {})["lease"] = lease
        try:
            await self.app(scope, receive, send)
        finally:
            lease.close()


request_log = logging.getLogger("gigaam.requests")
request_log.setLevel(logging.INFO)
request_log.propagate = False
request_log.addHandler(logging.StreamHandler())
request_log.addHandler(
    RotatingFileHandler(
        RUNTIME.request_log_path,
        maxBytes=RUNTIME.request_log_max_bytes,
        backupCount=RUNTIME.request_log_backups,
        encoding="utf-8",
    )
)


def linux_counters() -> dict[str, int]:
    counters: dict[str, int] = {}
    for scope, root in (("container", Path("/sys/fs/cgroup")), ("host", Path("/proc/pressure"))):
        for kind in ("cpu", "io", "memory"):
            path = root / (f"{kind}.pressure" if scope == "container" else kind)
            try:
                for line in path.read_text().splitlines():
                    label, *fields = line.split()
                    total = next(field for field in fields if field.startswith("total="))
                    counters[f"{scope}_{kind}_{label}_us"] = int(total.split("=")[1])
            except OSError, ValueError, StopIteration:
                continue
    add_cgroup_counters(counters)
    return counters


def add_cgroup_counters(counters: dict[str, int]) -> None:
    for name, fields in (
        ("cpu.stat", {"nr_throttled", "throttled_usec"}),
        ("memory.events", {"high", "max", "oom"}),
    ):
        try:
            for line in (Path("/sys/fs/cgroup") / name).read_text().splitlines():
                field, value = line.split()
                if field in fields:
                    counters[f"container_{name}_{field}"] = int(value)
        except OSError, ValueError:
            continue


def runqueue_ns() -> int | None:
    try:
        return int(Path("/proc/thread-self/schedstat").read_text().split()[1])
    except OSError, ValueError, IndexError:
        return None


@contextmanager
def measure_stage(metrics: dict[str, object], name: str) -> Iterator[None]:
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
        values: dict[str, int | float] = {
            "wall_ms": round(wall * 1000, 3),
            "process_cpu_ms": round(process_seconds * 1000, 3),
            "thread_cpu_ms": round(thread_seconds * 1000, 3),
            "major_faults": current_usage.ru_majflt - usage.ru_majflt,
            "voluntary_switches": current_usage.ru_nvcsw - usage.ru_nvcsw,
            "involuntary_switches": current_usage.ru_nivcsw - usage.ru_nivcsw,
        }
        if current_queue is not None and runqueue is not None:
            values["thread_runqueue_ms"] = round((current_queue - runqueue) / 1e6, 3)
        stages = cast(dict[str, dict[str, int | float]], metrics.setdefault("stages", {}))
        stage = stages.setdefault(name, {})
        for key, value in values.items():
            stage[key] = round(stage.get(key, 0) + value, 3) if isinstance(value, float) else stage.get(key, 0) + value
        stage["count"] = stage.get("count", 0) + 1


def error(request: Request, status: int, message: str) -> JSONResponse:
    metrics = cast(dict[str, object], request.state.metrics)
    metrics["error_reason"] = message
    return JSONResponse(
        {"error": {"message": message, "type": "invalid_request_error"}},
        status_code=status,
    )


async def authorize_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]], path: str
) -> Response:
    if path.startswith("/v1/") and not secrets.compare_digest(
        request.headers.get("authorization", "").encode(), f"Bearer {API_KEY}".encode()
    ):
        response = error(request, 401, "Invalid API key")
    elif request.method == "POST" and path == TRANSCRIPTIONS:
        size = request.headers.get("content-length")
        if size is not None and (not size.isdecimal() or int(size) > AUDIO.max_body_bytes):
            response = error(
                request,
                413 if size.isdecimal() else 400,
                f"Upload exceeds {AUDIO.max_body_bytes // 1024**3} GiB"
                if size.isdecimal()
                else "Invalid Content-Length",
            )
        else:
            response = await call_next(request)
    else:
        response = await call_next(request)
    return response


@app.middleware("http")
async def log_request(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    started = time.perf_counter()
    request_id = secrets.token_hex(8)
    path = get_route_path(request.scope)
    metrics: dict[str, object] = {}
    request.state.metrics = metrics
    request.state.started = started
    counters_before = linux_counters() if path == TRANSCRIPTIONS else {}
    status = 500
    try:
        response = await authorize_request(request, call_next, path)
        response.headers["X-Request-ID"] = request_id
        status = response.status_code
        return response
    finally:
        elapsed = time.perf_counter() - started
        if "response_format_seconds" in metrics:
            accounted = sum(
                cast(float, metrics[name])
                for name in (
                    "before_handler_seconds",
                    "worker_await_seconds",
                    "upload_cleanup_seconds",
                    "response_format_seconds",
                )
            )
            metrics["http_other_seconds"] = round(max(0.0, elapsed - accounted), 6)
        if counters_before:
            metrics["linux_deltas"] = {
                key: value - counters_before[key]
                for key, value in linux_counters().items()
                if key in counters_before and value >= counters_before[key]
            }
        request_log.info(
            json.dumps(
                {
                    "event": "http_request",
                    "timestamp": datetime.now(UTC).isoformat(),
                    "request_id": request_id,
                    "method": request.method,
                    "route": path if path in {"/health", "/v1/models", TRANSCRIPTIONS} else None,
                    "status": status,
                    "model": MODEL.name,
                    "revision": MODEL.revision,
                    "runtime": "pytorch",
                    "runtime_version": torch.__version__,
                    "request_seconds": round(elapsed, 6),
                    **metrics,
                }
            )
        )


app.add_middleware(LeaseMiddleware)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/models")
def models() -> dict[str, object]:
    return {"object": "list", "data": [{"id": MODEL.name, "object": "model", "created": 0, "owned_by": "local"}]}


OPTIONAL_DEFAULTS: dict[str, tuple[str | None, ...]] = {
    "language": (None, "", "ru", "en"),
    "prompt": (None, ""),
    "temperature": (None, "", "0", "0.0"),
    "chunking_strategy": (None, "auto"),
}
FORM_FIELD_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.\[\]-]{0,63}")
FORM_FIELDS = {"file", "model", "response_format", "stream", "timestamp_granularities[]", "timestamp_granularities"}


def record_form_metrics(metrics: dict[str, object], form: FormData, granularities: list[str]) -> None:
    file = form.get("file")
    model = form.get("model")
    response_format = form.get("response_format", "json")
    stream = form.get("stream")
    ignored = [name for name, defaults in OPTIONAL_DEFAULTS.items() if form.get(name) not in defaults]
    supplied_timecodes = form.getlist("timestamp_granularities[]") + form.getlist("timestamp_granularities")
    if len(supplied_timecodes) != len(granularities):
        ignored.append("timestamp_granularities")
    metrics.update(
        upload_bytes=file.size if isinstance(file, UploadFile) else None,
        prompt_ignored="prompt" in ignored,
        ignored_options=ignored,
        form_fields=sorted(name for name in form if FORM_FIELD_NAME.fullmatch(name)),
        unknown_option_count=len(set(form) - FORM_FIELDS - OPTIONAL_DEFAULTS.keys()),
        requested_model=model if model in {MODEL.name, "whisper-1"} else None,
        response_format=response_format if response_format in {"json", "text", "verbose_json"} else None,
        timestamp_granularities=granularities,
        stream=stream if stream in ("true", "false", "True", "False", "0", "1") else None,
    )


def requested_timecodes(form: FormData, response_format: str | UploadFile) -> list[str]:
    if response_format != "verbose_json":
        return []
    values = form.getlist("timestamp_granularities[]") + form.getlist("timestamp_granularities")
    return [value for value in values if isinstance(value, str) and value in {"segment", "word"}]


def validate_form(
    form: FormData,
    file: str | UploadFile | None,
    model: str | UploadFile | None,
    response_format: str | UploadFile,
) -> str | None:
    if not isinstance(file, UploadFile):
        return "An audio file is required"
    if model not in {MODEL.name, "whisper-1"}:
        return f"Use model {MODEL.name}"
    if response_format not in {"json", "text", "verbose_json"}:
        return "Supported response formats: json, text, verbose_json"
    if form.get("stream") not in (None, "", "false", "False", "0"):
        return "Streaming is not supported"
    return None


@app.post(TRANSCRIPTIONS, response_model=None)
async def transcribe(request: Request) -> JSONResponse | PlainTextResponse | dict[str, object]:
    size = request.headers.get("content-length")
    reserved = size is not None and size.isdecimal() and int(size) > SCHEDULING.call_body_bytes
    lease = getattr(request.state, "lease", None)
    own_lease = lease is None
    if own_lease:
        lease = RequestLease(inference_gate)
        request.state.lease = lease
    lease.worker_started()
    try:
        if reserved:
            lease.reserve()
        return await transcribe_request(request)
    except BackgroundBusyError:
        response = error(request, 429, "A long transcription is already running; please retry later")
        response.headers["Retry-After"] = str(SCHEDULING.retry_after_seconds)
        return response
    finally:
        if own_lease:
            lease.close()
        lease.worker_finished()


async def await_transcription(work: Callable[[], Result], metrics: dict[str, object], lease: RequestLease) -> Result:
    submitted = time.perf_counter()

    def run() -> Result:
        started = time.perf_counter()
        metrics["worker_queue_seconds"] = round(started - submitted, 6)
        try:
            return work()
        finally:
            metrics["worker_seconds"] = round(time.perf_counter() - started, 6)
            lease.worker_finished()

    lease.worker_started()
    task = asyncio.create_task(run_in_threadpool(run))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        completion = asyncio.gather(task, return_exceptions=True)
        while not completion.done():
            try:
                await asyncio.shield(completion)
            except asyncio.CancelledError:
                continue
        raise
    finally:
        elapsed = time.perf_counter() - submitted
        metrics["worker_await_seconds"] = round(elapsed, 6)
        if "worker_seconds" in metrics:
            resume = elapsed - cast(float, metrics["worker_queue_seconds"]) - cast(float, metrics["worker_seconds"])
            metrics["worker_resume_seconds"] = round(max(0.0, resume), 6)


async def transcribe_request(request: Request) -> JSONResponse | PlainTextResponse | dict[str, object]:
    metrics = cast(dict[str, object], request.state.metrics)
    lease = cast(RequestLease, request.state.lease)
    metrics.update(metrics_version=5, ffmpeg_runs=0)
    try:
        async with upload_form(request) as form:
            file = form.get("file")
            model = form.get("model")
            response_format = form.get("response_format", "json")
            granularities = requested_timecodes(form, response_format)
            record_form_metrics(metrics, form, granularities)
            validation_error = validate_form(form, file, model, response_format)
            if validation_error is not None:
                return error(request, 400, validation_error)
            file = cast(UploadFile, file)
            language = form.get("language") or "unknown"
            metrics["before_handler_seconds"] = round(time.perf_counter() - cast(float, request.state.started), 6)
            result = await await_transcription(
                partial(
                    transcribe_audio,
                    metrics,
                    partial(decode_pcm, file, metrics),
                    partial(
                        recognize,
                        engine,
                        inference_gate,
                        words="word" in granularities,
                        metrics=metrics,
                        measure_stage=measure_stage,
                        lease=lease,
                    ),
                ),
                metrics,
                lease,
            )
            cleanup_started = time.perf_counter()
        metrics["upload_cleanup_seconds"] = round(time.perf_counter() - cleanup_started, 6)
    except MultiPartException, KeyError:
        return error(request, 400, "Invalid multipart form")
    except UploadTooLargeError:
        return error(request, 413, f"Upload exceeds {AUDIO.max_body_bytes // 1024**3} GiB")
    except UploadStorageError, AudioStorageError:
        return error(request, 507, "Insufficient upload storage")
    except (AudioDecodeError, AudioDurationError) as exc:
        message = (
            "Unable to decode audio"
            if isinstance(exc, AudioDecodeError)
            else f"Audio must contain up to {AUDIO.max_duration_seconds // 3600} hours"
        )
        return error(request, 400, message)

    format_started = time.perf_counter()
    response = format_result(result, response_format, granularities, language)
    metrics["response_format_seconds"] = round(time.perf_counter() - format_started, 6)
    return response


def format_result(
    result: Result,
    response_format: str | UploadFile,
    granularities: list[str],
    language: str | UploadFile,
) -> PlainTextResponse | dict[str, object]:
    text = result["text"]
    if response_format == "text":
        return PlainTextResponse(text)
    if response_format == "json":
        return {"text": text}
    response: dict[str, object] = {
        "task": "transcribe",
        "language": {"ru": "russian", "en": "english"}.get(language, "unknown")
        if isinstance(language, str)
        else "unknown",
        "duration": result["duration"],
        "text": text,
    }
    if not granularities or "segment" in granularities:
        response["segments"] = [
            {"id": i, "start": segment["start"], "end": segment["end"], "text": segment["text"]}
            for i, segment in enumerate(result["segments"])
        ]
    if "word" in granularities:
        response["words"] = [word for segment in result["segments"] for word in segment.get("words", [])]
    return response
