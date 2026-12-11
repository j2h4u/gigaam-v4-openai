"""HTTP delivery: compose the OpenAI transcription endpoint from the service modules."""

import asyncio
import json
import logging
import os
import secrets
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from logging.handlers import RotatingFileHandler
from typing import cast

import anyio
import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette._utils import get_route_path
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

from gigaam_service.audio_io import AudioDecodeError, UploadStorageError, UploadTooLargeError, decode_pcm, upload_form
from gigaam_service.config import AUDIO, MODEL, RUNTIME, SCHEDULING, torch_cpu_threads
from gigaam_service.gigaam_adapter import DecodeOptions, Model, load_engine
from gigaam_service.gigaam_adapter import transcribe as recognize
from gigaam_service.openai_protocol import format_result, record_form_metrics, requested_timecodes, validate_form
from gigaam_service.scheduling import BackgroundBusyError, InferenceGate, RequestLease, admit, exceeds_dictation_upload
from gigaam_service.telemetry import linux_counters, measure_stage
from gigaam_service.transcription import AudioDurationError, PreparedPCM, Result, Segment, transcribe_audio

TRANSCRIPTIONS = "/v1/audio/transcriptions"
UPLOAD_TOO_LARGE = f"Upload exceeds {AUDIO.max_body_bytes // 1024**3} GiB"
request_log = logging.getLogger("gigaam.requests")


@dataclass(frozen=True, slots=True)
class ServiceState:
    """Process-wide resources that one application instance owns."""

    api_key: str
    engine: Model
    inference_gate: InferenceGate
    transcription_workers: anyio.CapacityLimiter
    memory_slots: threading.BoundedSemaphore


def service_state(request: Request) -> ServiceState:
    return cast(ServiceState, cast(FastAPI, request.app).state.service)


class LeaseMiddleware:
    def __init__(self, app: ASGIApp, gate: InferenceGate) -> None:
        self.app = app
        self.gate = gate

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        lease = RequestLease(self.gate)
        scope.setdefault("state", {})["lease"] = lease
        try:
            await self.app(scope, receive, send)
        finally:
            lease.close()


def configure_request_log() -> None:
    """Send request events to the container log and the rotating file on the state volume."""
    request_log.setLevel(logging.INFO)
    request_log.propagate = False
    for handler in list(request_log.handlers):
        request_log.removeHandler(handler)
        handler.close()
    request_log.addHandler(logging.StreamHandler())
    request_log.addHandler(
        RotatingFileHandler(
            RUNTIME.request_log_path,
            maxBytes=RUNTIME.request_log_max_bytes,
            backupCount=RUNTIME.request_log_backups,
            encoding="utf-8",
        )
    )


def error(request: Request, status: int, message: str) -> JSONResponse:
    metrics = cast(dict[str, object], request.state.metrics)
    metrics["error_reason"] = message
    return JSONResponse(
        {"error": {"message": message, "type": "invalid_request_error"}},
        status_code=status,
    )


def content_length(request: Request) -> int | None:
    """Return the declared body size; raise ValueError when the header is not a decimal number."""
    size = request.headers.get("content-length")
    if size is None:
        return None
    if not size.isdecimal():
        raise ValueError(size)
    return int(size)


def upload_size_error(request: Request) -> JSONResponse | None:
    try:
        size = content_length(request)
    except ValueError:
        return error(request, 400, "Invalid Content-Length")
    if size is not None and size > AUDIO.max_body_bytes:
        return error(request, 413, UPLOAD_TOO_LARGE)
    return None


async def authorize_request(
    request: Request, call_next: Callable[[Request], Awaitable[Response]], path: str
) -> Response:
    if path.startswith("/v1/") and not secrets.compare_digest(
        request.headers.get("authorization", "").encode(), f"Bearer {service_state(request).api_key}".encode()
    ):
        return error(request, 401, "Invalid API key")
    if request.method == "POST" and path == TRANSCRIPTIONS:
        rejection = upload_size_error(request)
        if rejection is not None:
            return rejection
    return await call_next(request)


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


async def health() -> dict[str, str]:
    return {"status": "ok"}


async def models() -> dict[str, object]:
    return {"object": "list", "data": [{"id": MODEL.name, "object": "model", "created": 0, "owned_by": "local"}]}


async def transcribe(request: Request) -> JSONResponse | PlainTextResponse | dict[str, object]:
    try:
        if exceeds_dictation_upload(content_length(request)):
            cast(RequestLease, request.state.lease).reserve()
        return await transcribe_request(request)
    except BackgroundBusyError:
        response = error(request, 429, "A background transcription is already running; please retry later")
        response.headers["Retry-After"] = str(SCHEDULING.retry_after_seconds)
        return response


async def await_transcription(
    work: Callable[[], Result], metrics: dict[str, object], workers: anyio.CapacityLimiter
) -> Result:
    """Run the work in a worker thread under the transcription limiter; return only after the worker exits."""
    submitted = time.perf_counter()

    def run() -> Result:
        started = time.perf_counter()
        metrics["worker_queue_seconds"] = round(started - submitted, 6)
        try:
            return work()
        finally:
            metrics["worker_seconds"] = round(time.perf_counter() - started, 6)

    task = asyncio.create_task(anyio.to_thread.run_sync(run, limiter=workers))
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


@dataclass(frozen=True, slots=True)
class AdmittedRecognition:
    """Recognition of one request's decoded audio at the priority that admission assigns."""

    engine: Model
    lease: RequestLease
    words: bool
    metrics: dict[str, object]

    def __call__(self, prepared: PreparedPCM) -> list[Segment]:
        interactive = admit(self.lease, prepared.samples, native_wav=prepared.native_wav)
        options = DecodeOptions(self.words, self.metrics, measure_stage, interactive=interactive)
        return recognize(self.engine, self.lease.gate, prepared.pcm, prepared.samples, options)


async def transcribe_request(request: Request) -> JSONResponse | PlainTextResponse | dict[str, object]:
    metrics = cast(dict[str, object], request.state.metrics)
    metrics.update(metrics_version=7, ffmpeg_runs=0)
    state = service_state(request)
    try:
        async with upload_form(request, state.memory_slots) as form:
            file = form.get("file")
            model = form.get("model")
            response_format = form.get("response_format", "json")
            granularities = requested_timecodes(form, response_format)
            record_form_metrics(metrics, form, granularities)
            validation_error = validate_form(form, file, model, response_format)
            if validation_error is not None:
                return error(request, 400, validation_error)
            file = cast(UploadFile, file)
            language = form.get("language")
            metrics["before_handler_seconds"] = round(time.perf_counter() - cast(float, request.state.started), 6)
            recognition = AdmittedRecognition(
                state.engine, cast(RequestLease, request.state.lease), "word" in granularities, metrics
            )
            result = await await_transcription(
                partial(transcribe_audio, metrics, partial(decode_pcm, file, metrics, state.memory_slots), recognition),
                metrics,
                state.transcription_workers,
            )
            cleanup_started = time.perf_counter()
        metrics["upload_cleanup_seconds"] = round(time.perf_counter() - cleanup_started, 6)
    except MultiPartException:
        return error(request, 400, "Invalid multipart form")
    except UploadTooLargeError:
        return error(request, 413, UPLOAD_TOO_LARGE)
    except UploadStorageError:
        return error(request, 507, "Insufficient upload storage")
    except (AudioDecodeError, AudioDurationError) as exc:
        message = (
            "Unable to decode audio"
            if isinstance(exc, AudioDecodeError)
            else f"Audio must be longer than 0 and at most {AUDIO.max_duration_seconds // 3600} hours"
        )
        return error(request, 400, message)

    format_started = time.perf_counter()
    body = format_result(result, response_format, granularities, language)
    response = PlainTextResponse(body) if isinstance(body, str) else body
    metrics["response_format_seconds"] = round(time.perf_counter() - format_started, 6)
    return response


def create_app() -> FastAPI:
    """Read the API key, open the request log, size PyTorch threads, load the model and return the application."""
    api_key = os.environ["API_KEY"]
    if not api_key:
        raise ValueError("API_KEY is required")
    configure_request_log()
    torch_threads = torch_cpu_threads()
    torch.set_num_threads(torch_threads)
    logging.getLogger("uvicorn.error").info("PyTorch CPU threads: %d", torch_threads)
    engine = load_engine()
    state = ServiceState(
        api_key,
        engine,
        InferenceGate(),
        anyio.CapacityLimiter(SCHEDULING.transcription_workers),
        threading.BoundedSemaphore(AUDIO.memory_slots),
    )

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.service = state
    app.middleware("http")(log_request)
    app.add_middleware(LeaseMiddleware, gate=state.inference_gate)
    app.get("/health")(health)
    app.get("/v1/models")(models)
    app.post(TRANSCRIPTIONS, response_model=None)(transcribe)
    return app
