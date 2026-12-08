import asyncio
import inspect
import io
import json
import logging
import threading
import types
import wave
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import partial
from typing import cast

import httpx
import pytest
from fastapi import Request
from starlette.datastructures import FormData, UploadFile
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from conftest import Client
from gigaam_service.transcription import PCM, Result, Segment

AUTH = {"Authorization": "Bearer test-key"}
PATH = "/v1/audio/transcriptions"
RESULT: Result = {
    "text": "hello world",
    "duration": 2.0,
    "segments": [
        {
            "start": 0.0,
            "end": 2.0,
            "text": "hello world",
            "words": [
                {"word": "hello", "start": 0.0, "end": 1.0},
            ],
        }
    ],
}


def post(client: Client, data: dict[str, str] | None = None, headers: dict[str, str] = AUTH) -> httpx.Response:
    return client.post(
        PATH, headers=headers, data=data or {"model": "gigaam-v4"}, files={"file": ("a.wav", b"audio", "audio/wav")}
    )


def test_auth_and_public_health(service: tuple[types.ModuleType, Client]) -> None:
    app, client = service
    assert inspect.iscoroutinefunction(cast(object, vars(app)["health"]))
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers=AUTH).json()["data"][0]["id"] == "gigaam-v4"
    assert post(client, headers={"Authorization": "Bearer wrong"}).status_code == 401


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "other"),
        ("response_format", "srt"),
        ("stream", "true"),
    ],
)
def test_reject_unsupported_parameters(service: tuple[types.ModuleType, Client], field: str, value: str) -> None:
    _, client = service
    data = {"model": "gigaam-v4", field: value}
    assert post(client, data).status_code == 400


def test_optional_form_variations_are_ignored_and_logged(
    service: tuple[types.ModuleType, Client], caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = service
    monkeypatch.setattr(app, "transcribe_audio", lambda *_args: RESULT)
    monkeypatch.setattr(logging.getLogger("gigaam.requests"), "propagate", True)

    response = post(
        client,
        {
            "model": "gigaam-v4",
            "language": "private-context",
            "temperature": "0.5",
            "chunking_strategy": "manual",
            "client_hint": "private-context",
            "private name": "hidden",
            "timestamp_granularities[]": "word",
        },
    )

    assert response.status_code == 200
    assert response.json() == {"text": "hello world"}
    assert "private-" not in caplog.text
    request = cast(dict[str, object], json.loads(caplog.records[-1].getMessage()))
    assert request["request_id"] == response.headers["X-Request-ID"]
    assert request["metrics_version"] == 5
    assert cast(float, request["worker_await_seconds"]) == pytest.approx(
        sum(cast(float, request[name]) for name in ("worker_queue_seconds", "worker_seconds", "worker_resume_seconds")),
        abs=0.000003,
    )
    assert cast(float, request["request_seconds"]) == pytest.approx(
        sum(
            cast(float, request[name])
            for name in (
                "before_handler_seconds",
                "worker_await_seconds",
                "upload_cleanup_seconds",
                "response_format_seconds",
                "http_other_seconds",
            )
        ),
        abs=0.000003,
    )
    assert request["ignored_options"] == ["language", "temperature", "chunking_strategy", "timestamp_granularities"]
    assert request["unknown_option_count"] == 2
    assert request["form_fields"] == [
        "chunking_strategy",
        "client_hint",
        "file",
        "language",
        "model",
        "temperature",
        "timestamp_granularities[]",
    ]

    response = post(
        client,
        {
            "model": "gigaam-v4",
            "response_format": "verbose_json",
            "timestamp_granularities[]": "character",
            "timestamp_granularities": "word",
        },
    )
    assert response.status_code == 200
    assert response.json()["words"] == RESULT["segments"][0]["words"]


def test_reject_bad_request_and_length(service: tuple[types.ModuleType, Client]) -> None:
    _, client = service
    assert client.post(PATH, headers=AUTH, data={"model": "gigaam-v4"}).status_code == 400
    assert client.post(PATH, headers={**AUTH, "Content-Length": "bad"}).status_code == 400
    assert client.post(PATH, headers={**AUTH, "Content-Length": str(12 * 1024**3 + 1)}).status_code == 413


def test_response_formats_and_timestamps(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = service
    calls: list[object] = []

    def recognize(_metrics: object, _decode: object, recognize: partial[list[Segment]]) -> Result:
        calls.append(cast(object, recognize.keywords["words"]))
        return RESULT

    monkeypatch.setattr(app, "transcribe_audio", recognize)
    assert post(client, {"model": "gigaam-v4", "prompt": "client context"}).json() == {"text": "hello world"}
    assert post(client, {"model": "whisper-1", "response_format": "text"}).text == "hello world"
    response = cast(
        dict[str, object],
        post(client, {"model": "gigaam-v4", "response_format": "verbose_json", "language": "ru"}).json(),
    )
    assert response["language"] == "russian"
    assert response["segments"] == [{"id": 0, "start": 0.0, "end": 2.0, "text": "hello world"}]
    response = cast(
        dict[str, object],
        post(
            client, {"model": "gigaam-v4", "response_format": "verbose_json", "timestamp_granularities[]": "word"}
        ).json(),
    )
    assert response["words"] == RESULT["segments"][0]["words"]
    assert "segments" not in response
    assert calls == [False, False, False, True]


@pytest.mark.parametrize(
    ("exception", "status"),
    [
        ("UploadTooLargeError", 413),
        ("UploadStorageError", 507),
        ("AudioStorageError", 507),
        ("AudioDecodeError", 400),
        ("AudioDurationError", 400),
    ],
)
def test_transcription_errors(
    service: tuple[types.ModuleType, Client],
    monkeypatch: pytest.MonkeyPatch,
    exception: str,
    status: int,
) -> None:
    app, client = service

    def fail(*_args: object) -> None:
        raise cast(type[Exception], getattr(app, exception))

    monkeypatch.setattr(app, "transcribe_audio", fail)
    assert post(client).status_code == status


def test_background_busy_returns_retry(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gigaam_service.gigaam_adapter import BackgroundBusyError

    app, client = service

    def fail(*_args: object) -> None:
        raise BackgroundBusyError

    monkeypatch.setattr(app, "transcribe_audio", fail)
    response = post(client)
    assert response.status_code == 429
    assert response.headers["retry-after"] == "60"
    assert "retry" in response.json()["error"]["message"]


def test_estimated_long_request_is_refused_before_upload(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gigaam_service.config import SCHEDULING
    from gigaam_service.gigaam_adapter import InferenceGate

    app, client = service
    gate = InferenceGate()
    monkeypatch.setattr(app, "inference_gate", gate)

    def fail(*_args: object) -> None:
        pytest.fail("upload was parsed")

    monkeypatch.setattr(app, "upload_form", fail)
    with gate.job(required=True):
        response = post(client, headers={**AUTH, "Content-Length": str(SCHEDULING.call_body_bytes + 1)})
    assert response.status_code == 429
    assert response.headers["retry-after"] == str(SCHEDULING.retry_after_seconds)


@pytest.mark.parametrize(("extra", "reserved"), [(0, False), (1, True)])
def test_estimated_length_reservation(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch, extra: int, reserved: bool
) -> None:
    from gigaam_service.config import SCHEDULING
    from gigaam_service.gigaam_adapter import BackgroundBusyError, InferenceGate, RequestLease

    app, client = service
    gate = InferenceGate()
    monkeypatch.setattr(app, "inference_gate", gate)

    async def handle(request: Request) -> dict[str, bool]:
        assert cast(RequestLease, request.state.lease).reserved_for(gate) is reserved
        if reserved:
            with pytest.raises(BackgroundBusyError), gate.job(required=True):
                pass
        return {"reserved": reserved}

    monkeypatch.setattr(app, "transcribe_request", handle)
    response = post(client, headers={**AUTH, "Content-Length": str(SCHEDULING.call_body_bytes + extra)})
    assert response.json() == {"reserved": reserved}
    with gate.job(required=True):
        pass


def test_estimated_length_releases_reservation_on_error(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gigaam_service.config import SCHEDULING
    from gigaam_service.gigaam_adapter import InferenceGate

    app, client = service
    gate = InferenceGate()
    monkeypatch.setattr(app, "inference_gate", gate)

    async def fail(_request: Request) -> dict[str, bool]:
        raise RuntimeError("failed")

    monkeypatch.setattr(app, "transcribe_request", fail)
    with pytest.raises(RuntimeError, match="failed"):
        post(client, headers={**AUTH, "Content-Length": str(SCHEDULING.call_body_bytes + 1)})
    with gate.job(required=True):
        pass


@pytest.mark.parametrize("cancellations", [1, 2])
def test_cancellation_keeps_reservation_until_worker_finishes(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch, cancellations: int
) -> None:
    from gigaam_service.config import SCHEDULING
    from gigaam_service.gigaam_adapter import BackgroundBusyError, InferenceGate

    app, _ = service
    gate = InferenceGate()
    monkeypatch.setattr(app, "inference_gate", gate)
    started, release = threading.Event(), threading.Event()
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 160)
    audio.seek(0)

    def work(_engine: object, _gate: object, pcm: PCM, _samples: int, **_kwargs: object) -> list[Segment]:
        started.set()
        assert release.wait(timeout=5)
        assert pcm.read() == b"\0\0" * 160
        return RESULT["segments"]

    monkeypatch.setattr(app, "recognize", work)

    @asynccontextmanager
    async def upload(_request: Request) -> AsyncIterator[FormData]:
        try:
            yield FormData({"model": "gigaam-v4", "file": UploadFile(file=audio)})
        finally:
            audio.close()

    monkeypatch.setattr(app, "upload_form", upload)

    async def check() -> None:
        request = Request(
            {"type": "http", "headers": [(b"content-length", str(SCHEDULING.call_body_bytes + 1).encode())]}
        )
        request.state.metrics = {}
        request.state.started = 0.0
        handler = cast(Callable[[Request], Awaitable[object]], vars(app)["transcribe"])
        task = asyncio.ensure_future(handler(request))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            for _ in range(cancellations):
                task.cancel()
                done, _ = await asyncio.wait({task}, timeout=0.05)
                assert not done
            with pytest.raises(BackgroundBusyError), gate.job(required=True):
                pass
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        with gate.job(required=True):
            pass

    asyncio.run(check())


def reserve_late(early: bool, metrics: dict[str, object], _decode: object, recognize: partial[list[Segment]]) -> Result:
    from gigaam_service.gigaam_adapter import RequestLease

    if not early and metrics["upload_bytes"] == 1:
        cast(RequestLease, recognize.keywords["lease"]).reserve()
    return RESULT


@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize("send_fails", [True, False])
def test_reservation_lasts_through_response_send(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch, early: bool, send_fails: bool
) -> None:
    from gigaam_service.config import SCHEDULING
    from gigaam_service.gigaam_adapter import InferenceGate

    app, _ = service
    monkeypatch.setattr(app, "inference_gate", InferenceGate())

    monkeypatch.setattr(app, "transcribe_audio", partial(reserve_late, early))

    async def check() -> None:
        sending, release = asyncio.Event(), asyncio.Event()
        asgi_app = cast(ASGIApp, app.app)

        async def delayed(scope: Scope, receive: Receive, send: Send) -> None:
            async def send_with_barrier(message: Message) -> None:
                if message["type"] == "http.response.body":
                    sending.set()
                    await release.wait()
                    if send_fails:
                        raise OSError("send failed")
                await send(message)

            await asgi_app(scope, receive, send_with_barrier)

        async with (
            httpx.AsyncClient(transport=httpx.ASGITransport(app=delayed), base_url="http://test") as slow,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi_app), base_url="http://test") as client,
        ):
            headers = dict(AUTH)
            if early:
                headers["Content-Length"] = str(SCHEDULING.call_body_bytes + 1)
            kwargs = {"headers": headers, "data": {"model": "gigaam-v4"}, "files": {"file": ("a.wav", b"a")}}

            def request(client: httpx.AsyncClient) -> httpx.Request:
                built = client.build_request("POST", PATH, **kwargs)
                if not early:
                    del built.headers["content-length"]
                return built

            task = asyncio.create_task(slow.send(request(slow)))
            await asyncio.wait_for(sending.wait(), 5)
            response = await client.send(request(client))
            assert response.status_code == 429
            assert response.headers["retry-after"] == str(SCHEDULING.retry_after_seconds)
            short = await client.post(PATH, headers=AUTH, data={"model": "gigaam-v4"}, files={"file": ("a.wav", b"ab")})
            assert short.status_code == 200
            release.set()
            if send_fails:
                with pytest.raises(OSError, match="send failed"):
                    await task
            else:
                assert (await task).status_code == 200
            assert (await client.post(PATH, **kwargs)).status_code == 200

    asyncio.run(check())


@pytest.mark.parametrize("header,status", [({}, 401), ({**AUTH, "Content-Length": "999999999999"}, 413)])
def test_prefixed_route_checks_before_receiving_body(
    service: tuple[types.ModuleType, Client], header: dict[str, str], status: int
) -> None:
    app, _ = service

    async def check() -> None:
        async def body() -> AsyncIterator[bytes]:
            pytest.fail("request body was read")
            yield b""

        transport = httpx.ASGITransport(app=cast(ASGIApp, app.app), root_path="/prefix")
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/prefix" + PATH, headers=header, content=body())
        assert response.status_code == status

    asyncio.run(check())


def test_disconnect_during_upload_releases_both_reservations(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from starlette.requests import ClientDisconnect

    from gigaam_service import audio_io
    from gigaam_service.config import SCHEDULING
    from gigaam_service.gigaam_adapter import InferenceGate

    app, _ = service
    slots = threading.BoundedSemaphore(1)
    gate = InferenceGate()
    monkeypatch.setattr(audio_io, "_memory_slots", slots)
    monkeypatch.setattr(app, "inference_gate", gate)
    monkeypatch.setattr(app, "transcribe_audio", lambda *_args: pytest.fail("disconnected before recognition"))
    messages: list[Message] = [
        {
            "type": "http.request",
            "body": b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\naudio',
            "more_body": True,
        },
        {"type": "http.disconnect"},
    ]

    async def check() -> None:
        async def disconnected(scope: Scope, _receive: Receive, send: Send) -> None:
            async def receive() -> Message:
                return messages.pop(0)

            await cast(ASGIApp, app.app)(scope, receive, send)

        transport = httpx.ASGITransport(app=disconnected)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            headers = {
                **AUTH,
                "Content-Type": "multipart/form-data; boundary=x",
                "Content-Length": str(SCHEDULING.call_body_bytes + 1),
            }
            with pytest.raises(ClientDisconnect):
                await client.post(PATH, headers=headers)
        with gate.job(required=True):
            assert slots.acquire(blocking=False)
            slots.release()

    asyncio.run(check())


@pytest.mark.integration
def test_wav_upload_through_audio_pipeline(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import wave

    app, client = service

    def forbid_spool(_limit: int) -> None:
        pytest.fail("Native WAV was copied to a second spool")

    from gigaam_service import transcription

    monkeypatch.setattr(transcription, "spooled_pcm", forbid_spool)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 160)

    def recognize(_engine: object, _lock: object, pcm: PCM, samples: int, **_kwargs: object) -> list[Segment]:
        assert samples == 160
        assert pcm.read() == b"\0\0" * 160
        return [{"text": "hello", "start": 0, "end": 0.01, "words": []}]

    monkeypatch.setattr(app, "recognize", recognize)
    response = client.post(
        PATH,
        headers=AUTH,
        data={"model": "gigaam-v4", "response_format": "verbose_json"},
        files={"file": ("a.wav", buffer.getvalue(), "audio/wav")},
    )
    assert response.status_code == 200
    assert response.json()["text"] == "hello"
    assert response.json()["duration"] == 0.01
