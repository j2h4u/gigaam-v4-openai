import asyncio
import inspect
import io
import json
import logging
import threading
import types
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import partial
from typing import cast

import httpx
import pytest
from fastapi import Request
from starlette.datastructures import FormData, UploadFile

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
    from gigaam_service.gigaam_adapter import BackgroundBusyError, InferenceGate

    app, client = service
    gate = InferenceGate()
    monkeypatch.setattr(app, "inference_gate", gate)

    async def handle(_request: object, *, background_reserved: bool) -> dict[str, bool]:
        assert background_reserved is reserved
        if reserved:
            with pytest.raises(BackgroundBusyError), gate.job(required=True):
                pass
        return {"reserved": background_reserved}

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

    async def fail(_request: object, *, background_reserved: bool) -> dict[str, bool]:
        assert background_reserved
        raise RuntimeError("failed")

    monkeypatch.setattr(app, "transcribe_request", fail)
    with pytest.raises(RuntimeError, match="failed"):
        post(client, headers={**AUTH, "Content-Length": str(SCHEDULING.call_body_bytes + 1)})
    with gate.job(required=True):
        pass


def test_cancellation_keeps_reservation_until_worker_finishes(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gigaam_service.config import SCHEDULING
    from gigaam_service.gigaam_adapter import BackgroundBusyError, InferenceGate

    app, _ = service
    gate = InferenceGate()
    monkeypatch.setattr(app, "inference_gate", gate)
    started, release = threading.Event(), threading.Event()

    def work(*_args: object) -> Result:
        started.set()
        assert release.wait(timeout=5)
        return RESULT

    monkeypatch.setattr(app, "transcribe_audio", work)

    @asynccontextmanager
    async def upload(_request: Request) -> AsyncIterator[FormData]:
        yield FormData({"model": "gigaam-v4", "file": UploadFile(file=io.BytesIO(b"audio"))})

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
            task.cancel()
            done, _ = await asyncio.wait({task}, timeout=0.1)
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


@pytest.mark.integration
def test_wav_upload_through_audio_pipeline(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import wave

    app, client = service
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
