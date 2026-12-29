"""HTTP delivery: compose the OpenAI transcription endpoint from the service modules."""

import asyncio
import json
import logging
import os
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from http import HTTPStatus
from logging.handlers import RotatingFileHandler
from typing import cast

import anyio
import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from starlette._utils import get_route_path
from starlette.datastructures import MutableHeaders, UploadFile
from starlette.formparsers import MultiPartException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from gigaam_service.audio_io import AudioDecodeError, UploadStorageError, UploadTooLargeError, decode_pcm, upload_form
from gigaam_service.config import AUDIO, MODEL, RUNTIME, SCHEDULING, torch_cpu_threads
from gigaam_service.gigaam_adapter import DecodeOptions, Model, RecognitionStoppedError, load_engine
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
        {
            "error": {
                "message": message,
                "type": {429: "rate_limit_error", 507: "server_error"}.get(status, "invalid_request_error"),
            }
        },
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


def authorize_request(request: Request, path: str) -> JSONResponse | None:
    if path.startswith("/v1/") and not secrets.compare_digest(
        request.headers.get("authorization", "").encode(), f"Bearer {service_state(request).api_key}".encode()
    ):
        return error(request, 401, "Invalid API key")
    if request.method == "POST" and path == TRANSCRIPTIONS:
        rejection = upload_size_error(request)
        if rejection is not None:
            return rejection
    return None


def request_event(
    request: Request, request_id: str, status: int, elapsed: float, counters_before: dict[str, int]
) -> str:
    metrics = cast(dict[str, object], request.state.metrics)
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
    path = get_route_path(request.scope)
    return json.dumps(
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


def quiet_health(request: Request, status: int, completed: bool, finished: float | None, failed: bool) -> bool:
    return (
        request.method == "GET"
        and get_route_path(request.scope) == "/health"
        and HTTPStatus.OK <= status < HTTPStatus.MULTIPLE_CHOICES
        and completed
        and finished is not None
        and not failed
    )


class RequestLogMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.log_workers = anyio.CapacityLimiter(1)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = time.perf_counter()
        request = Request(scope, receive)
        request_id = secrets.token_hex(8)
        metrics: dict[str, object] = {}
        request.state.metrics = metrics
        request.state.started = started
        counters_before = linux_counters() if get_route_path(scope) == TRANSCRIPTIONS else {}
        status = 500
        finished: float | None = None
        completed = False

        async def send_response(message: Message) -> None:
            nonlocal status, finished
            if message["type"] == "http.response.start":
                status = cast(int, message["status"])
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            try:
                await send(message)
            except BaseException:
                finished = time.perf_counter()
                metrics["send_failed"] = True
                raise
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                finished = time.perf_counter()

        try:
            await self.app(scope, receive, send_response)
            completed = True
        finally:
            if not quiet_health(request, status, completed, finished, bool(metrics.get("send_failed"))):
                elapsed = (finished if finished is not None else time.perf_counter()) - started
                event = request_event(request, request_id, status, elapsed, counters_before)
                with anyio.CancelScope(shield=True):
                    await anyio.to_thread.run_sync(request_log.info, event, limiter=self.log_workers)


class AuthorizationMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            rejection = authorize_request(Request(scope, receive), get_route_path(scope))
            if rejection is not None:
                await rejection(scope, receive, send)
                return
        await self.app(scope, receive, send)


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
    except RecognitionStoppedError:
        return error(request, 499, "Client disconnected")


async def await_transcription(
    work: Callable[[], Result],
    metrics: dict[str, object],
    workers: anyio.CapacityLimiter,
    receive: Receive,
    disconnected: threading.Event,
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

    async def watch_disconnect() -> None:
        while (await receive())["type"] != "http.disconnect":
            pass
        disconnected.set()

    watcher = asyncio.create_task(watch_disconnect())
    task = asyncio.create_task(anyio.to_thread.run_sync(run, limiter=workers))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        completion = asyncio.gather(task, return_exceptions=True)
        with anyio.CancelScope(shield=True):
            while not completion.done():
                try:
                    await asyncio.shield(completion)
                except asyncio.CancelledError:
                    continue
        raise
    finally:
        watcher.cancel()
        with anyio.CancelScope(shield=True):
            await asyncio.gather(watcher, return_exceptions=True)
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
    disconnected: threading.Event = field(default_factory=threading.Event)

    def __call__(self, prepared: PreparedPCM) -> list[Segment]:
        interactive = admit(self.lease, prepared.samples)
        options = DecodeOptions(
            self.words, self.metrics, measure_stage, interactive=interactive, disconnected=self.disconnected
        )
        return recognize(self.engine, self.lease.gate, prepared.pcm, prepared.samples, options)


async def transcribe_request(request: Request) -> JSONResponse | PlainTextResponse | dict[str, object]:
    metrics = cast(dict[str, object], request.state.metrics)
    metrics.update(metrics_version=10, pyav_runs=0)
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
                partial(transcribe_audio, metrics, partial(decode_pcm, file, metrics), recognition),
                metrics,
                state.transcription_workers,
                request.receive,
                recognition.disconnected,
            )
            if recognition.disconnected.is_set():
                raise RecognitionStoppedError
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
            else f"Audio must be at least 20 ms and at most {AUDIO.max_duration_seconds // 3600} hours"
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
    app.add_middleware(AuthorizationMiddleware)
    app.add_middleware(LeaseMiddleware, gate=state.inference_gate)
    app.add_middleware(RequestLogMiddleware)
    app.get("/health")(health)
    app.get("/v1/models")(models)
    app.post(TRANSCRIPTIONS, response_model=None)(transcribe)
    return app
